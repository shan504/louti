#!/usr/bin/env python3
"""Bound browser click time to robot ROS time without altering either clock.

Foxglove's built-in pose publisher stamps clicks with browser Date.now().
This explicit, one-use challenge handshake measures that clock independently
of pose messages. No robot commands, ROS services or system clock changes occur.
"""
import json
import math
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


HELP = '请在运行 Foxglove 的电脑打开 http://192.168.1.230:8767 校准点位时间'
PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>室内巡检 · 点位时间校准</title>
<style>body{font:18px system-ui,sans-serif;max-width:680px;margin:9vh auto;padding:24px;color:#152635;background:#f3f6f8}main{background:white;padding:30px;border-radius:16px}h1{font-size:26px}#state{font-size:22px;font-weight:700;color:#17653a;white-space:pre-wrap}#detail{line-height:1.6;white-space:pre-wrap}button{font:inherit;background:#17653a;color:white;border:0;border-radius:8px;padding:12px 22px;cursor:pointer}</style>
<main><h1>室内巡检：点位时间校准</h1><p id="state">正在校准……</p>
<p id="detail">请在使用 Foxglove 的同一台电脑打开本页。</p>
<button id="retry">重新校准</button><p>成功后返回 Foxglove：先设置初始位姿，再添加目标。建议保留本页；每 30 秒自动刷新校准。</p>
<p>只同步点位消息的时间换算，不修改电脑或机器狗系统时间，也不发送运动指令。</p></main>
<script>
let busy=false;
async function calibrate(){
 if(busy)return;busy=true;
 try{
  let s;
  for(let attempt=0;attempt<3;attempt++){
   try{
    const challenge=await fetch('/challenge',{cache:'no-store'});
    if(!challenge.ok)throw Error('无法获取校准请求');
    const c=await challenge.json();
    const r=await fetch('/calibrate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nonce:c.nonce,client_time_ms:Date.now()})});
    s=await r.json();if(!r.ok||!s.ready)throw Error(s.error||s.reason||'校准失败');
    break;
   }catch(e){if(attempt===2)throw e;await new Promise(resolve=>setTimeout(resolve,120));}
  }
  document.getElementById('state').textContent='校准成功，可以返回 Foxglove 点位';
  document.getElementById('state').style.color='#17653a';
  document.getElementById('detail').textContent='电脑与机器狗时间差：'+s.offset_seconds.toFixed(3)+' 秒\n测量不确定度：±'+(s.uncertainty_seconds*1000).toFixed(1)+' 毫秒\n更新时间：'+new Date().toLocaleTimeString();
 }catch(e){
  document.getElementById('state').textContent='校准未完成';document.getElementById('state').style.color='#b22222';
  document.getElementById('detail').textContent=String(e.message||e)+'。请保持无线连接后点击重新校准。';
 }finally{busy=false;}
}
document.getElementById('retry').onclick=calibrate;
calibrate();setInterval(calibrate,30000);
</script></html>'''.encode('utf-8')


class OperatorClock:
    MAX_RTT = .12
    # Worst-case offset error plus its uncertainty must fit the click validator's
    # 100 ms future window, including asymmetric Wi-Fi request/response delays.
    MAX_UNCERTAINTY = .045
    TTL = 6 * 60 * 60
    CLOCK_JUMP = .25

    def __init__(self, now_ros_ns, now_monotonic=None):
        self._ros = now_ros_ns
        self._mono = now_monotonic or time.monotonic
        self._lock = threading.RLock()
        self._pending = {}
        self._calibration = None
        self._generation = 0
        self._reason = HELP
        self.session = secrets.token_hex(16)
        self._server = None
        self._thread = None

    def _check(self, ros, mono):
        calibration = self._calibration
        if calibration is None:
            return False
        elapsed = mono - calibration['mono']
        if elapsed < 0 or elapsed > self.TTL:
            self._reason = '点位时间校准已过期；' + HELP
        elif abs((ros-calibration['ros'])*1e-9-elapsed) > self.CLOCK_JUMP:
            self._reason = '机器狗时钟发生变化，旧校准已失效；' + HELP
        else:
            return True
        self._calibration = None
        self._pending.clear()
        return False

    def challenge(self):
        with self._lock:
            ros, mono = int(self._ros()), float(self._mono())
            self._check(ros, mono)
            self._pending = {key: value for key, value in self._pending.items()
                             if 0 <= mono-value[1] <= self.MAX_RTT}
            if len(self._pending) >= 16:
                self._pending.pop(next(iter(self._pending)))
            nonce = secrets.token_urlsafe(24)
            self._pending[nonce] = (ros, mono)
            return {'nonce': nonce, 'session': self.session, 'server_time_ns': ros}

    def calibrate(self, nonce, client_time_ms):
        with self._lock:
            if not isinstance(nonce, str) or len(nonce) > 128:
                raise ValueError('校准请求无效，请重新校准')
            issued = self._pending.pop(nonce, None)
            if issued is None:
                raise ValueError('校准请求已使用或已过期，请重新校准')
            if (isinstance(client_time_ms, bool) or not isinstance(client_time_ms, int)
                    or not 0 < client_time_ms < 10**15):
                raise ValueError('电脑时间格式无效，请重新校准')
            ros, mono = int(self._ros()), float(self._mono())
            elapsed = mono-issued[1]
            if not math.isfinite(elapsed) or not 0 <= elapsed <= self.MAX_RTT:
                raise ValueError('校准网络延迟超过 120 毫秒，请重新校准')
            ros_elapsed = (ros-issued[0])*1e-9
            if abs(ros_elapsed-elapsed) > self.CLOCK_JUMP or ros_elapsed < 0:
                self._calibration = None
                self._reason = '校准期间机器狗时钟发生变化；' + HELP
                raise ValueError(self._reason)
            uncertainty = max(0, (ros-issued[0]+1)//2)+2000000
            if uncertainty > int(self.MAX_UNCERTAINTY*1e9):
                raise ValueError('校准时间不确定度过大，请重新校准')
            self._generation += 1
            self._calibration = {
                'offset': (issued[0]+ros)//2-client_time_ms*1000000,
                # Include browser millisecond quantization and clock call ordering.
                'uncertainty': uncertainty,
                'mono': mono, 'ros': ros,
            }
            self._reason = '点位时间已校准'
            return self.status()

    def translate(self, source_ns, now_ros_ns):
        with self._lock:
            if isinstance(source_ns, bool) or not isinstance(source_ns, int) or source_ns <= 0:
                raise ValueError('点位缺少有效时间戳，请重新点击')
            if not self._check(int(now_ros_ns), float(self._mono())):
                raise ValueError(self._reason)
            calibration = self._calibration
            return source_ns+calibration['offset'], calibration['uncertainty']

    def status(self):
        with self._lock:
            ros, mono = int(self._ros()), float(self._mono())
            ready = self._check(ros, mono)
            calibration = self._calibration
            return {
                'ready': ready, 'reason': self._reason, 'session': self.session,
                'generation': self._generation,
                'offset_seconds': calibration['offset']*1e-9 if ready else None,
                'uncertainty_seconds': calibration['uncertainty']*1e-9 if ready else None,
                'age_seconds': max(0., mono-calibration['mono']) if ready else None,
                'calibrated_ros_ns': calibration['ros'] if ready else None,
            }

    def is_ready(self):
        return self.status()['ready']

    def start_server(self, host='0.0.0.0', port=8767):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def reply(self, status, data, content_type='application/json; charset=utf-8'):
                payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode('utf-8')
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == '/':
                    self.reply(200, PAGE, 'text/html; charset=utf-8')
                elif self.path == '/challenge':
                    self.reply(200, owner.challenge())
                elif self.path == '/status':
                    self.reply(200, owner.status())
                else:
                    self.reply(404, {'error': '页面不存在'})

            def do_POST(self):
                if self.path != '/calibrate':
                    self.reply(404, {'error': '页面不存在'})
                    return
                try:
                    origin = urlsplit(self.headers.get('Origin', ''))
                    host_header = self.headers.get('Host', '')
                    if (origin.scheme != 'http' or not host_header or
                            origin.netloc.lower() != host_header.lower() or
                            origin.username is not None or origin.password is not None or
                            origin.path not in ('', '/') or origin.query or origin.fragment):
                        self.reply(403, {'ready': False, 'error': '请从校准页面执行操作'})
                        return
                    if self.headers.get('Content-Type', '').split(';', 1)[0].strip().lower() != 'application/json':
                        raise ValueError('校准数据格式无效')
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 2048:
                        raise ValueError('校准数据长度无效')
                    self.connection.settimeout(2.)
                    data = json.loads(self.rfile.read(length))
                    if not isinstance(data, dict) or set(data) != {'nonce', 'client_time_ms'}:
                        raise ValueError('校准数据字段无效')
                    self.reply(200, owner.calibrate(data['nonce'], data['client_time_ms']))
                except (ValueError, TypeError, UnicodeDecodeError, TimeoutError) as exc:
                    self.reply(400, {'ready': False, 'error': str(exc)})

        with self._lock:
            if self._server is not None:
                return self._server.server_address
            self._server = ThreadingHTTPServer((host, port), Handler)
            self._server.daemon_threads = True
            self._thread = threading.Thread(target=self._server.serve_forever,
                                            name='louti-operator-clock', daemon=True)
            self._thread.start()
            return self._server.server_address

    start = start_server

    def close(self):
        with self._lock:
            server, thread = self._server, self._thread
            self._server = self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2.)
