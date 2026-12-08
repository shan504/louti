from glob import glob
from setuptools import setup

setup(
    name='louti_bringup', version='0.1.0', packages=['louti_bringup'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/louti_bringup']),
        ('share/louti_bringup', ['package.xml']),
        ('share/louti_bringup/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    entry_points={'console_scripts': [
        'body_adapter = louti_bringup.body_adapter:main',
        'control_gate = louti_bringup.control_gate:main',
        'sensor_clock = louti_bringup.sensor_clock:main',
        'route_recorder = louti_bringup.routes:record_main',
        'route_guard = louti_bringup.routes:guard_main',
    ]},
)
