"""Protect independent checkouts and test the actual generated gravity patch."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fetch_dependencies", ROOT / "scripts/fetch_dependencies.py")
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)
EIGEN = Path(os.environ.get("LOUTI_EIGEN_INCLUDE_DIR", "/usr/include/eigen3"))
IMU_HISTORY_CONTEXT = """  angvel_last     = Zero3d;
  angvel_last       = Zero3d;
    last_imu_   = meas.imu.back();

    state_ikfom imu_state = kf_state.get_x();"""


def compile_and_run(code):
    with tempfile.TemporaryDirectory() as tmp:
        source, executable = Path(tmp) / "regression.cpp", Path(tmp) / "regression"
        source.write_text(code)
        subprocess.run(["g++", "-std=c++17", str(source), "-o", str(executable)], check=True)
        subprocess.run([str(executable)], check=True)


class DependencyIsolationTests(unittest.TestCase):
    def test_nonempty_unowned_destination_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            sentinel = dest / "existing.txt"
            sentinel.write_text("do not alter")
            with self.assertRaisesRegex(RuntimeError, "unowned"):
                fetch.validate_destination(dest, {"repositories": []})
            self.assertEqual(sentinel.read_text(), "do not alter")
            self.assertFalse((dest / ".louti-dependencies.json").exists())

    def test_changed_manifest_requires_new_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            fetch.validate_destination(dest, {"repositories": [{"name": "a"}]})
            with self.assertRaisesRegex(RuntimeError, "manifest changed"):
                fetch.validate_destination(dest, {"repositories": [{"name": "b"}]})
            self.assertEqual(json.loads((dest / ".louti-dependencies.json").read_text())["repositories"], [{"name": "a"}])

    def test_symlink_destination_cannot_redirect_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "protected"
            target.mkdir()
            link = Path(tmp) / "link"
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                fetch.validate_destination(link, {"repositories": []})
            self.assertEqual(list(target.iterdir()), [])

    def test_copy_refuses_to_overwrite_existing_local_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, target = Path(tmp) / "upstream", Path(tmp) / "local"
            original.write_text("upstream")
            target.write_text("my edits")
            with self.assertRaisesRegex(RuntimeError, "differs"):
                fetch.copy_exact(original, target)
            self.assertEqual(target.read_text(), "my edits")

    def test_patch_rejects_ambiguous_or_changed_upstream(self):
        with self.assertRaises(RuntimeError):
            fetch.patch_imu("unexpected source")
        with self.assertRaises(RuntimeError):
            fetch.patch_imu("  init_state.grav = S2(- mean_acc / mean_acc.norm() * G_m_s2);\n" * 2)

    def test_runtime_guard_helpers_are_idempotent_and_reject_changed_context(self):
        mapping = "            p_imu->Process(Measures, kf, feats_undistort);"
        for helper, original, mutation in (
                (fetch.patch_missing_imu_guard, mapping,
                 ("feats_undistort->clear();", "feats_undistort->reserve(1);")),
                (fetch.patch_imu_initialization, IMU_HISTORY_CONTEXT,
                 ("last_lidar_end_time_ = meas.lidar_end_time;", "last_lidar_end_time_ = 0;"))):
            with self.subTest(helper=helper.__name__):
                patched = helper(original)
                self.assertEqual(helper(patched), patched)
                with self.assertRaises(RuntimeError):
                    helper("unexpected source")
                with self.assertRaises(RuntimeError):
                    helper(original + "\n" + original)
                with self.assertRaises(RuntimeError):
                    helper(patched.replace(*mutation))
                with self.assertRaises(RuntimeError):
                    helper(patched + "\n" + original)

    @unittest.skipUnless(shutil.which("g++"), "C++ compiler required (present in Docker/CI)")
    def test_actual_missing_imu_guard_prevents_old_cloud_reuse_and_publication(self):
        # Execute the generated production block with a nonempty previous cloud.
        # Both an empty IMU window and a Process early return must stop mapping.
        original = "            p_imu->Process(Measures, kf, feats_undistort);"
        body = fetch.patch_missing_imu_guard(original)
        code = r'''
#include <memory>
#include <vector>
#define RCLCPP_WARN_THROTTLE(...) (++warnings)
struct Measurement { std::vector<int> imu; };
struct Processor {
    int calls = 0;
    bool early_return = false;
    void Process(const Measurement& meas, int, std::shared_ptr<std::vector<int>> cloud) {
        ++calls;
        if (meas.imu.empty() || early_return) return;
        cloud->push_back(42);
    }
};
struct Node {
    Measurement Measures;
    Processor processor;
    Processor* p_imu = &processor;
    int kf = 0, warnings = 0, filter_updates = 0, maps = 0, publications = 0;
    std::shared_ptr<std::vector<int>> feats_undistort =
        std::make_shared<std::vector<int>>(1, 9);
    void run() {
''' + body + r'''
        if (feats_undistort->empty()) return;
        ++filter_updates;
        ++maps;
        ++publications;
    }
    void run_unprotected() {
''' + original + r'''
        if (feats_undistort->empty()) return;
        ++filter_updates;
        ++maps;
        ++publications;
    }
};
int main() {
    Node old;
    old.run_unprotected();
    if (old.publications != 1 || old.maps != 1 || old.filter_updates != 1 ||
        *old.feats_undistort != std::vector<int>{9}) return 10;
    Node n;
    n.run();
    if (!n.feats_undistort->empty() || n.processor.calls || n.publications ||
        n.filter_updates || n.maps || n.warnings != 1) return 1;
    n.Measures.imu.push_back(1);
    n.run();
    if (*n.feats_undistort != std::vector<int>{42} || n.processor.calls != 1 ||
        n.publications != 1 || n.filter_updates != 1 || n.maps != 1) return 2;
    n.processor.early_return = true;
    n.run();
    if (!n.feats_undistort->empty() || n.processor.calls != 2 ||
        n.publications != 1 || n.filter_updates != 1 || n.maps != 1) return 3;
    return 0;
}
'''
        compile_and_run(code)

    @unittest.skipUnless(shutil.which("g++"), "C++ compiler required (present in Docker/CI)")
    def test_actual_imu_history_patch_anchors_first_prediction_at_init_scan_end(self):
        generated = fetch.patch_imu_initialization(IMU_HISTORY_CONTEXT)
        constructor = generated[generated.index("  // LOUTI: initialize IMU propagation history on constructor."):
                                generated.index("  angvel_last     = Zero3d;")]
        reset = generated[generated.index("  // LOUTI: initialize IMU propagation history on reset."):
                          generated.index("  angvel_last       = Zero3d;")]
        finish = generated[generated.index("    // LOUTI: static initialization ends"):
                           generated.index("    state_ikfom imu_state")]
        code = r'''
#include <array>
#include <cmath>
#include <limits>
const std::array<double, 3> Zero3d{0, 0, 0};
struct State {
    std::array<double, 3> acc_s_last;
    double last_lidar_end_time_;
    void construct() {
''' + constructor + r'''
    }
    void reset() {
''' + reset + r'''
    }
    void finish_init(double scan_end) {
        struct { double lidar_end_time; } meas{scan_end};
''' + finish + r'''
    }
};
int main() {
    State s;
    s.acc_s_last.fill(std::numeric_limits<double>::quiet_NaN());
    s.last_lidar_end_time_ = std::numeric_limits<double>::quiet_NaN();
    s.construct();
    if (s.acc_s_last != Zero3d || s.last_lidar_end_time_ != -1.0) return 1;
    s.finish_init(100.05);
    if (s.last_lidar_end_time_ != 100.05 || s.acc_s_last != Zero3d) return 2;
    // The next IMU pair straddles initialization's scan end. Its usable dt is
    // 10 ms, not the whole 20 ms pair and never an interval from epoch zero.
    const double first_tail = 100.06;
    if (std::abs((first_tail - s.last_lidar_end_time_) - 0.01) > 1e-10) return 3;
    s.acc_s_last = {1, 2, 3};
    s.reset();
    if (s.acc_s_last != Zero3d || s.last_lidar_end_time_ != -1.0) return 4;
    s.finish_init(200.1);
    if (s.last_lidar_end_time_ != 200.1) return 5;
    return 0;
}
'''
        compile_and_run(code)

    @unittest.skipUnless(shutil.which("g++") and (EIGEN / "Eigen/Geometry").exists(),
                         "Eigen C++ headers required (present in Docker/CI)")
    def test_actual_gravity_patch_handles_tilt_scale_and_invalid_input(self):
        # Compile the exact production patch body, not a Python reimplementation.
        generated = fetch.patch_imu("  init_state.grav = S2(- mean_acc / mean_acc.norm() * G_m_s2);\n"
                                    + IMU_HISTORY_CONTEXT)
        end = "  init_state.grav = S2(V3D(0.0, 0.0, -G_m_s2));"
        body = generated[generated.index("  // LOUTI:"):generated.index(end) + len(end)]
        code = r'''
#include <Eigen/Geometry>
#include <cmath>
#include <stdexcept>
#include <limits>
using V3D = Eigen::Vector3d;
using SO3 = Eigen::Quaterniond;
using S2 = Eigen::Vector3d;
const double G_m_s2 = 9.809;
struct State { SO3 rot; S2 grav; };
State initialize(const V3D& mean_acc) {
    State init_state;
''' + body + r'''
    return init_state;
}
int main() {
    const V3D samples[] = {
        V3D(0,0,1), V3D(0,0,-1), V3D(0.6,0,0.8),
        V3D(0.3,-0.4,0.7), V3D(0,1,0), V3D(-9.809,0,0)
    };
    for (const auto& a : samples) {
        const State s = initialize(a);
        if ((s.rot * a.normalized() - V3D::UnitZ()).norm() > 1e-10) return 1;
        if ((s.rot * (a.normalized() * G_m_s2) + s.grav).norm() > 1e-9) return 2;
        if (std::abs(s.rot.toRotationMatrix().determinant()-1.0) > 1e-10) return 3;
    }
    for (const auto& a : {V3D(0,0,0), V3D(std::numeric_limits<double>::quiet_NaN(),0,1)}) {
        bool rejected = false;
        try { (void)initialize(a); } catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) return 4;
    }
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source, executable = Path(tmp) / "gravity.cpp", Path(tmp) / "gravity"
            source.write_text(code)
            subprocess.run(["g++", "-std=c++17", "-I" + str(EIGEN), str(source), "-o", str(executable)], check=True)
            subprocess.run([str(executable)], check=True)


if __name__ == "__main__":
    unittest.main()
