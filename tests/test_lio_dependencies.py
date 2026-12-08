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

    @unittest.skipUnless(shutil.which("g++") and (EIGEN / "Eigen/Geometry").exists(),
                         "Eigen C++ headers required (present in Docker/CI)")
    def test_actual_gravity_patch_handles_tilt_scale_and_invalid_input(self):
        # Compile the exact production patch body, not a Python reimplementation.
        generated = fetch.patch_imu("  init_state.grav = S2(- mean_acc / mean_acc.norm() * G_m_s2);")
        body = generated[generated.index("  // LOUTI:"):]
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
