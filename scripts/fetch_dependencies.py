#!/usr/bin/env python3
"""Fetch only pinned LOUTI dependencies into a new, dedicated directory.

This never executes upstream build.sh, alters host packages, or writes a farm
workspace. Existing source changes cause an error rather than a reset/cleanup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PATCH_VERSION = "louti-fastlio-zup-map-imu-guards-v2"
IMU_BLOB = "f35378f9d100843995e117a9fe8236294bd9b34e"
MAPPING_BLOB = "d441261cf44a01649cb7f7ffcae19127521c18c0"


def run(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=True)
    return result.stdout.strip()


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError("Pinned patch context changed; refusing to guess")
    return source.replace(old, new, 1)


def patch_missing_imu_guard(source: str) -> str:
    """Reject scans without IMU coverage; never reuse a prior output cloud."""
    original = "            p_imu->Process(Measures, kf, feats_undistort);"
    marker = "            // LOUTI: clear the prior scan before any IMU early return."
    replacement = marker + """
            feats_undistort->clear();
            if (Measures.imu.empty())
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "LOUTI: dropping LiDAR scan without IMU coverage");
                return;
            }
""" + original
    if marker in source:
        if source.count(replacement) != 1 or source.count(original) != 1:
            raise RuntimeError("Existing missing-IMU guard differs; refusing to guess")
        return source
    return replace_once(source, original, replacement)


def patch_imu_initialization(source: str) -> str:
    """Initialize propagation history and anchor it at the last init scan end."""
    replacements = []
    for context, original in (
            ("constructor", "  angvel_last     = Zero3d;"),
            ("reset", "  angvel_last       = Zero3d;")):
        marker = f"  // LOUTI: initialize IMU propagation history on {context}."
        replacement = (marker + "\n  acc_s_last = Zero3d;\n"
                       "  last_lidar_end_time_ = -1.0;\n" + original)
        replacements.append((marker, original, replacement))
    original = """    last_imu_   = meas.imu.back();

    state_ikfom imu_state = kf_state.get_x();"""
    marker = "    // LOUTI: static initialization ends at this scan's actual end time."
    replacement = """    last_imu_   = meas.imu.back();
""" + marker + """
    last_lidar_end_time_ = meas.lidar_end_time;
    acc_s_last = Zero3d;

    state_ikfom imu_state = kf_state.get_x();"""
    replacements.append((marker, original, replacement))
    for marker, original, replacement in replacements:
        if marker in source:
            if (source.count(replacement) != 1 or
                    source.count(original) != replacement.count(original)):
                raise RuntimeError("Existing IMU initialization guard differs; refusing to guess")
        else:
            source = replace_once(source, original, replacement)
    return source


def patch_imu(source: str) -> str:
    """Make +Z oppose gravity, including when the sensor is mounted at a tilt."""
    source = replace_once(source, "  init_state.grav = S2(- mean_acc / mean_acc.norm() * G_m_s2);",
        """  // LOUTI: this world must be gravity-aligned for 3-D ground planning.
  // Re-evaluate consistently on every initialization update while stationary.
  const double acc_norm = mean_acc.norm();
  if (!std::isfinite(acc_norm) || acc_norm < 1e-6)
    throw std::runtime_error("LOUTI: invalid gravity estimate during initialization");
  const Eigen::Quaterniond q_world_imu = Eigen::Quaterniond::FromTwoVectors(
      mean_acc / acc_norm, V3D(0.0, 0.0, 1.0)).normalized();
  init_state.rot = SO3(q_world_imu);
  init_state.grav = S2(V3D(0.0, 0.0, -G_m_s2));""")
    return patch_imu_initialization("#include <cmath>\n#include <stdexcept>\n" + source)


def patch_mapping(source: str) -> str:
    source = replace_once(source, """void save_to_pcd()
{
    pcl::PCDWriter pcd_writer;
    pcd_writer.writeBinary(map_file_path, *pcl_wait_pub);
}""", """bool save_to_pcd()
{
    // LOUTI: save the bounded, current ikd-tree map, not an ever-growing
    // visualization accumulator. This does not implement relocalization.
    if (map_file_path.empty() || ikdtree.Root_Node == nullptr) return false;
    PointVector points;
    ikdtree.flatten(ikdtree.Root_Node, points, NOT_RECORD);
    if (points.empty()) return false;
    pcl::PointCloud<PointType> cloud;
    cloud.points.assign(points.begin(), points.end());
    cloud.width = static_cast<uint32_t>(cloud.points.size());
    cloud.height = 1;
    cloud.is_dense = false;
    pcl::PCDWriter pcd_writer;
    return pcd_writer.writeBinary(map_file_path, cloud) == 0;
}""")
    source = replace_once(source, """        if (pcd_save_en)
        {
            save_to_pcd();
            res->success = true;
            res->message = "Map saved.";
        }
        else
        {
            res->success = false;
            res->message = "Map save disabled.";
        }""", """        // LOUTI: explicit saves do not enable upstream streaming accumulation.
        try
        {
            res->success = save_to_pcd();
            res->message = res->success ? "Current LIO window saved." :
                "Map empty or file write failed; no map was saved.";
        }
        catch (const std::exception & error)
        {
            res->success = false;
            res->message = std::string("Map write failed: ") + error.what();
        }""")
    # Frame IDs are constants in this revision. Keep them separate from Go2 TF.
    source = source.replace('"camera_init"', '"louti_world"')
    source = source.replace('"body"', '"louti_imu"')
    return patch_missing_imu_guard(source)


def prepare_patch(repo: Path, relative: str, expected_blob: str, transform) -> None:
    blob = run("git", "rev-parse", "HEAD:" + relative, cwd=repo)
    if blob != expected_blob:
        raise RuntimeError(f"Unexpected base blob for {relative}: {blob}")
    original = subprocess.run(["git", "show", "HEAD:" + relative], cwd=repo,
                              check=True, stdout=subprocess.PIPE).stdout.decode()
    prepared = transform(original)
    target = repo / relative
    current = target.read_text()
    if current not in (original, prepared):
        raise RuntimeError(f"Local edits in {target}; leaving them untouched")
    if current != prepared:
        target.write_text(prepared)


def validate_destination(dest: Path, manifest: dict) -> None:
    if dest.is_symlink():
        raise RuntimeError("Dependency root must not be a symlink")
    marker = dest / ".louti-dependencies.json"
    if dest.exists() and any(dest.iterdir()) and not marker.is_file():
        raise RuntimeError(f"Refusing non-empty unowned destination: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior.get("repositories") != manifest["repositories"]:
            raise RuntimeError("Dependency manifest changed; use a fresh destination")
    else:
        marker.write_text(json.dumps(manifest, indent=2) + "\n")


def checkout(dest: Path, spec: dict) -> Path:
    repo = dest / spec["directory"]
    if repo.is_symlink():
        raise RuntimeError(f"Refusing symlink checkout: {repo}")
    if not repo.exists():
        repo.mkdir(parents=True)
        run("git", "init", "-q", str(repo))
        run("git", "remote", "add", "origin", spec["url"], cwd=repo)
    if not (repo / ".git").exists():
        raise RuntimeError(f"Refusing non-git dependency path: {repo}")
    if run("git", "remote", "get-url", "origin", cwd=repo) != spec["url"]:
        raise RuntimeError(f"Wrong origin in {repo}; not changing it")
    has_head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=repo,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if has_head:
        if run("git", "rev-parse", "HEAD", cwd=repo) != spec["commit"]:
            raise RuntimeError(f"Wrong commit in {repo}; refusing checkout over edits")
    else:
        # Sparse-checkout prevents downloading Unitree's unrelated binary SDKs.
        if spec.get("sparse_paths"):
            run("git", "sparse-checkout", "init", "--cone", cwd=repo)
            run("git", "sparse-checkout", "set", *spec["sparse_paths"], cwd=repo)
            run("git", "fetch", "--depth", "1", "--filter=blob:none", "origin", spec["commit"], cwd=repo)
        else:
            run("git", "fetch", "--depth", "1", "origin", spec["commit"], cwd=repo)
        run("git", "checkout", "--detach", spec["commit"], cwd=repo)
    if run("git", "rev-parse", "HEAD", cwd=repo) != spec["commit"]:
        raise RuntimeError(f"Commit verification failed: {repo}")
    allowed = {"src/IMU_Processing.hpp", "src/laserMapping.cpp"} if spec["name"] == "fast_lio" else set()
    changed = set(run("git", "diff", "--name-only", "HEAD", cwd=repo).splitlines())
    if changed - allowed:
        raise RuntimeError(f"Unexpected source edits in {repo}: {sorted(changed - allowed)}")
    for relative, commit in spec.get("submodules", {}).items():
        sub = repo / relative
        recorded = run("git", "rev-parse", "HEAD:" + relative, cwd=repo)
        if recorded != commit:
            raise RuntimeError(f"Unexpected submodule gitlink: {relative}")
        if not (sub / ".git").exists():
            run("git", "submodule", "update", "--init", "--depth", "1", "--", relative, cwd=repo)
        if run("git", "rev-parse", "HEAD", cwd=sub) != commit:
            raise RuntimeError(f"Unexpected submodule HEAD: {relative}")
        if run("git", "status", "--porcelain", cwd=sub):
            raise RuntimeError(f"Modified submodule: {relative}")
    return repo


def copy_exact(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise RuntimeError(f"Refusing symlink target: {target}")
    data = source.read_bytes()
    if target.exists() and target.read_bytes() != data:
        raise RuntimeError(f"Existing file differs: {target}; leaving it untouched")
    if not target.exists():
        target.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / ".deps")
    parser.add_argument("--manifest", type=Path, default=ROOT / "docker/dependencies.lock.json")
    args = parser.parse_args()
    dest = args.dest.absolute()
    manifest = json.loads(args.manifest.read_text())
    validate_destination(dest, manifest)
    checkouts = {}
    for spec in manifest["repositories"]:
        print(f"Fetching/verifying {spec['name']} @ {spec['commit']}", flush=True)
        checkouts[spec["name"]] = checkout(dest, spec)
    fast = checkouts["fast_lio"]
    prepare_patch(fast, "src/IMU_Processing.hpp", IMU_BLOB, patch_imu)
    prepare_patch(fast, "src/laserMapping.cpp", MAPPING_BLOB, patch_mapping)
    driver = checkouts["livox_ros_driver2"]
    copy_exact(driver / "package_ROS2.xml", driver / "package.xml")
    unitree = checkouts["unitree_ros2"]
    package = unitree / "cyclonedds_ws/src/unitree/unitree_api"
    for path in sorted(package.rglob("*")):
        if path.is_file():
            copy_exact(path, dest / "src/unitree_api" / path.relative_to(package))
    copy_exact(unitree / "LICENSE", dest / "src/unitree_api/LICENSE")
    receipt = {"patch_version": PATCH_VERSION, "repositories": manifest["repositories"],
               "patched_sha256": {str(path.relative_to(fast)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (fast / "src/IMU_Processing.hpp", fast / "src/laserMapping.cpp")}}
    (dest / "PREPARED.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Prepared source-only dependencies in {dest}. No hardware or host packages changed.")


if __name__ == "__main__":
    main()
