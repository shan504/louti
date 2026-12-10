"""Network restoration is constrained to the known wired sensor, never Wi-Fi."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('lidar_network', ROOT / 'scripts/lidar_network.py')
network = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(network)

CONFIG = {'Mid360s': {'host_net_info': [{'host_ip': '192.168.1.5'}]},
          'lidar_configs': [{'ip': '192.168.1.156'}]}


class FakeIP:
    def __init__(self, alias=False, route=False):
        self.addresses = [
            {'ifname': 'eth0', 'flags': ['UP'], 'addr_info': [{'local': '192.168.123.18', 'prefixlen': 24}]},
            {'ifname': 'wlan0', 'flags': ['UP'], 'addr_info': [{'local': '192.168.1.230', 'prefixlen': 24}]},
        ]
        if alias:
            self.addresses[0]['addr_info'].append({'local': '192.168.1.5', 'prefixlen': 32})
        self.routes = ([{'dst': '192.168.1.156', 'dev': 'eth0', 'prefsrc': '192.168.1.5'}]
                       if route else [])
        self.commands = []
        self.force_route = None

    @property
    def mutations(self):
        return [cmd for cmd in self.commands if '-j' not in cmd]

    def __call__(self, command):
        self.commands.append(command)
        args = command[2:] if command[:2] == ['sudo', '-n'] else command
        if args == ['ip', '-j', '-4', 'addr', 'show']:
            return json.dumps(self.addresses)
        if args == ['ip', '-j', '-4', 'route', 'show', 'exact', '192.168.1.156/32']:
            return json.dumps(self.routes)
        if args == ['ip', '-j', '-4', 'route', 'get', '192.168.1.156']:
            return json.dumps(self.force_route if self.force_route is not None else
                              self.routes or [{'dev': 'wlan0', 'prefsrc': '192.168.1.230'}])
        if args == ['ip', 'addr', 'add', '192.168.1.5/32', 'dev', 'eth0']:
            self.addresses[0]['addr_info'].append({'local': '192.168.1.5', 'prefixlen': 32})
            return ''
        if args == ['ip', 'route', 'replace', '192.168.1.156/32', 'dev', 'eth0', 'src', '192.168.1.5']:
            self.routes = [{'dst': '192.168.1.156', 'dev': 'eth0', 'prefsrc': '192.168.1.5'}]
            return ''
        raise AssertionError('Unexpected command: ' + repr(command))


class LidarNetworkTests(unittest.TestCase):
    def test_missing_alias_and_wifi_route_restore_only_two_specific_entries(self):
        fake = FakeIP()
        before = copy.deepcopy(fake.addresses)
        result = network.ensure_network(CONFIG, configure=True, runner=fake, uid=1000)
        self.assertEqual(result['changes'], ['address', 'route'])
        self.assertEqual(fake.mutations, [
            ['sudo', '-n', 'ip', 'addr', 'add', '192.168.1.5/32', 'dev', 'eth0'],
            ['sudo', '-n', 'ip', 'route', 'replace', '192.168.1.156/32', 'dev', 'eth0', 'src', '192.168.1.5'],
        ])
        self.assertEqual(fake.addresses[1], before[1])
        self.assertEqual(fake.addresses[0]['addr_info'][0], before[0]['addr_info'][0])
        network.ensure_network(CONFIG, configure=True, runner=fake, uid=1000)
        self.assertEqual(len(fake.mutations), 2)

    def test_already_correct_network_is_read_only_even_configure(self):
        fake = FakeIP(alias=True, route=True)
        self.assertEqual(network.ensure_network(CONFIG, configure=True, runner=fake, uid=0)['changes'], [])
        self.assertEqual(fake.mutations, [])

    def test_check_only_reports_missing_without_mutation(self):
        fake = FakeIP()
        with self.assertRaisesRegex(network.NetworkError, '--configure'):
            network.ensure_network(CONFIG, runner=fake)
        self.assertEqual(fake.mutations, [])

    def test_host_address_on_wifi_is_not_moved_or_duplicated(self):
        fake = FakeIP()
        fake.addresses[1]['addr_info'].append({'local': '192.168.1.5'})
        with self.assertRaisesRegex(network.NetworkError, '其它接口'):
            network.ensure_network(CONFIG, configure=True, runner=fake)
        self.assertEqual(fake.mutations, [])

    def test_wrong_or_missing_interface_changes_nothing(self):
        for interface in ('wlan0', 'eth1', 'eth0;true'):
            fake = FakeIP()
            with self.assertRaises(network.NetworkError):
                network.ensure_network(CONFIG, interface, True, runner=fake)
            self.assertEqual(fake.commands, [])
        fake = FakeIP()
        fake.addresses.pop(0)
        with self.assertRaisesRegex(network.NetworkError, '找不到'):
            network.ensure_network(CONFIG, configure=True, runner=fake)
        self.assertEqual(fake.mutations, [])

    def test_invalid_or_conflicting_addresses_rejected_before_changes(self):
        for address in ('0.0.0.0', '127.0.0.1', '224.1.2.3', '255.255.255.255', '::1', '192.168.1.156'):
            config = copy.deepcopy(CONFIG)
            config['Mid360s']['host_net_info'][0]['host_ip'] = address
            fake = FakeIP()
            with self.assertRaises(network.NetworkError):
                network.ensure_network(config, configure=True, runner=fake)
            self.assertEqual(fake.commands, [])
        fake = FakeIP()
        fake.addresses[1]['addr_info'].append({'local': '192.168.1.156'})
        with self.assertRaisesRegex(network.NetworkError, '雷达 IP'):
            network.ensure_network(CONFIG, configure=True, runner=fake)
        self.assertEqual(fake.mutations, [])

    def test_effective_policy_route_must_match_after_configuring(self):
        fake = FakeIP()
        fake.force_route = [{'dev': 'wlan0', 'prefsrc': '192.168.1.230', 'gateway': '192.168.1.1'}]
        with self.assertRaisesRegex(network.NetworkError, '实际路由'):
            network.ensure_network(CONFIG, configure=True, runner=fake, uid=0)
        self.assertEqual(len(fake.mutations), 2)
        self.assertTrue(all(cmd[0] == 'ip' for cmd in fake.mutations))


if __name__ == '__main__':
    unittest.main()
