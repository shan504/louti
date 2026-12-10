#!/usr/bin/env python3
"""Check or restore this Go2's confirmed wired MID360S receive address.

The existing farm runtime established an additional host /32 on eth0 and a
single-device /32 route. This independent helper restores that network state
from the indoor copy of the real driver configuration, without running or
changing any farm code. It never changes a default route or an existing address.
"""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import subprocess


class NetworkError(ValueError):
    pass


def sensor_addresses(config):
    if not isinstance(config, dict):
        raise NetworkError('雷达配置必须是 JSON 对象')
    sensors = config.get('lidar_configs')
    section = config.get('Mid360s')
    if not isinstance(sensors, list) or len(sensors) != 1 or not isinstance(section, dict):
        raise NetworkError('必须使用当前实机的单雷达 Mid360s 配置')
    hosts = section.get('host_net_info')
    if isinstance(hosts, dict):
        hosts = [hosts]
    if not isinstance(hosts, list) or not hosts or any(not isinstance(row, dict) for row in hosts):
        raise NetworkError('Mid360s.host_net_info 缺失或格式错误')
    try:
        host_values = {row['host_ip'] for row in hosts}
        if len(host_values) != 1:
            raise NetworkError('雷达配置必须只有一个实际接收 IPv4 地址')
        host = ipaddress.IPv4Address(host_values.pop())
        lidar = ipaddress.IPv4Address(sensors[0]['ip'])
    except (KeyError, TypeError, ipaddress.AddressValueError) as exc:
        raise NetworkError('雷达配置中的 host_ip 或 lidar_configs.ip 无效') from exc
    if host == lidar or any(ip.is_unspecified or ip.is_loopback or ip.is_multicast
                            or ip.is_reserved or int(ip) == 0xffffffff
                            for ip in (host, lidar)):
        raise NetworkError('主机与雷达必须使用两个不同的有效单播 IPv4 地址')
    return str(host), str(lidar)


def run_command(arguments):
    try:
        return subprocess.run(arguments, check=True, text=True, capture_output=True,
                              timeout=10).stdout
    except FileNotFoundError as exc:
        raise NetworkError('缺少 ip 或 sudo 命令；没有安装或更改系统') from exc
    except subprocess.TimeoutExpired as exc:
        raise NetworkError('网络命令超时：' + ' '.join(arguments)) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or '').strip()
        raise NetworkError('网络命令失败：' + ' '.join(arguments) + '\n' + detail) from exc


def _read_json(runner, arguments):
    try:
        result = json.loads(runner(arguments))
    except (json.JSONDecodeError, TypeError) as exc:
        raise NetworkError('ip 命令未返回有效 JSON，未继续配置网络') from exc
    if not isinstance(result, list):
        raise NetworkError('ip 命令返回了意外格式，未继续配置网络')
    return result


def _direct_route(row, interface, host):
    return (row.get('dev') == interface and
            row.get('prefsrc', row.get('src')) == host and
            not row.get('gateway') and row.get('type', 'unicast') == 'unicast')


def ensure_network(config, interface='eth0', configure=False, *, runner=run_command, uid=None):
    """Only mutate the confirmed eth0 host alias and this sensor's exact route."""
    if interface != 'eth0':
        raise NetworkError('本机已确认的雷达有线接口是 eth0；拒绝修改其它接口')
    host, lidar = sensor_addresses(config)
    addresses = _read_json(runner, ['ip', '-j', '-4', 'addr', 'show'])
    devices = [row for row in addresses if row.get('ifname') == interface]
    if len(devices) != 1:
        raise NetworkError('找不到已确认的雷达接口 eth0；没有修改网络')
    if 'UP' not in devices[0].get('flags', []):
        raise NetworkError('eth0 未启用；请检查原有有线连接，没有修改网络')
    host_interfaces = set()
    for device in addresses:
        for address in device.get('addr_info', []):
            if address.get('local') == lidar:
                raise NetworkError('雷达 IP 已被本机接口使用，拒绝更改网络')
            if address.get('local') == host:
                host_interfaces.add(device.get('ifname'))
    if host_interfaces - {interface}:
        raise NetworkError('雷达接收地址 ' + host + ' 已在其它接口；拒绝移动或重复添加')
    need_address = not host_interfaces
    destination = lidar + '/32'
    routes = _read_json(runner, ['ip', '-j', '-4', 'route', 'show', 'exact', destination])
    need_route = not any(_direct_route(row, interface, host) and
                         row.get('dst') in (lidar, destination) for row in routes)
    if not configure and (need_address or need_route):
        missing = []
        if need_address:
            missing.append('eth0 缺少雷达接收地址 ' + host)
        if need_route:
            missing.append('缺少 ' + destination + ' 的 eth0 直连源地址路由')
        raise NetworkError('；'.join(missing) + '。可用 --configure 恢复此实机配置')
    changes = []
    prefix = [] if (os.geteuid() if uid is None else uid) == 0 else ['sudo', '-n']
    if need_address:
        runner(prefix + ['ip', 'addr', 'add', host + '/32', 'dev', interface])
        changes.append('address')
    if need_route:
        runner(prefix + ['ip', 'route', 'replace', destination, 'dev', interface, 'src', host])
        changes.append('route')
    # The effective route can differ under policy routing: never report ready
    # based only on a successful `route replace` call.
    actual = _read_json(runner, ['ip', '-j', '-4', 'route', 'get', lidar])
    if len(actual) != 1 or not _direct_route(actual[0], interface, host):
        raise NetworkError('雷达实际路由仍不是 eth0 直连且源地址为 ' + host +
                           '；停止启动，不改默认路由或其它接口')
    verified = _read_json(runner, ['ip', '-j', '-4', 'addr', 'show'])
    locations = {device.get('ifname') for device in verified
                 for address in device.get('addr_info', []) if address.get('local') == host}
    if locations != {interface}:
        raise NetworkError('雷达接收地址验证失败；停止启动，不移动已有地址')
    return {'interface': interface, 'host_ip': host, 'lidar_ip': lidar, 'changes': changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, help='室内导入的实际 Livox JSON')
    parser.add_argument('--interface', default='eth0')
    parser.add_argument('--configure', action='store_true', help='补充缺失的 eth0 接收地址和单雷达路由')
    args = parser.parse_args()
    try:
        result = ensure_network(json.loads(args.config.read_text()), args.interface, args.configure)
    except (OSError, ValueError) as exc:
        parser.exit(1, '雷达网络未就绪：' + str(exc) + '\n')
    action = '已恢复' if result['changes'] else '已核验'
    print(f"雷达网络{action}：{result['interface']} {result['host_ip']} → {result['lidar_ip']}；保留原网卡地址和默认路由")


if __name__ == '__main__':
    main()
