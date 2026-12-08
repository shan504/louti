import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[1]/'scripts/import_hardware.py'
spec=importlib.util.spec_from_file_location('hardware_import',path)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class HardwareImportTests(unittest.TestCase):
    def test_existing_farm_mount_format(self):
        mod.validate_mount(dict(parent='base_link',child='livox_frame',xyz=[.2,0.,.15],xyzw=[0.,0.,0.,1.]))
    def test_wrong_transform_direction_rejected(self):
        with self.assertRaises(ValueError):
            mod.validate_mount(dict(parent='livox_frame',child='base_link',xyz=[0.,0.,0.],xyzw=[0.,0.,0.,1.]))
    def test_units_and_invalid_quaternion_rejected(self):
        for xyz,q in [([200.,0.,150.],[0.,0.,0.,1.]),([.2,0.,.15],[0.,0.,0.,0.])]:
            with self.assertRaises(ValueError):
                mod.validate_mount(dict(parent='base_link',child='livox_frame',xyz=xyz,xyzw=q))
    def test_driver_cannot_apply_mount_a_second_time(self):
        good=dict(Mid360s={},lidar_configs=[dict(ip='192.0.2.10',extrinsic_parameter=dict(roll=0,pitch=0,yaw=0,x=0,y=0,z=0))])
        mod.validate_livox(good)
        good['lidar_configs'][0]['extrinsic_parameter']['pitch']=30.
        with self.assertRaises(ValueError): mod.validate_livox(good)
    def test_mid360_is_not_silently_treated_as_mid360s(self):
        with self.assertRaises(ValueError):
            mod.validate_livox(dict(MID360={},lidar_configs=[dict(ip='192.0.2.10')]))


if __name__=='__main__': unittest.main()
