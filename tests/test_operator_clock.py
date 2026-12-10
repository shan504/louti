import http.client
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('operator_clock', ROOT/'visualization/operator_clock.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeClock:
    def __init__(self):
        self.ros = 1796878000000000000
        self.mono = 100.

    def advance(self, seconds, ros_seconds=None):
        self.mono += seconds
        self.ros += round((seconds if ros_seconds is None else ros_seconds)*1e9)


class OperatorClockTests(unittest.TestCase):
    def setUp(self):
        self.time = FakeClock()
        self.clock = MODULE.OperatorClock(lambda: self.time.ros, lambda: self.time.mono)

    def tearDown(self):
        self.clock.close()

    def calibrate(self, skew_seconds=120.):
        c = self.clock.challenge()
        self.time.advance(.01)
        client_ms = round(self.time.ros/1e6+skew_seconds*1000)
        self.time.advance(.01)
        status = self.clock.calibrate(c['nonce'], client_ms)
        return c, status

    def test_unknown_click_never_calibrates_clock(self):
        with self.assertRaisesRegex(ValueError, '8767'):
            self.clock.translate(self.time.ros+120000000000, self.time.ros)
        self.assertFalse(self.clock.is_ready())

    def test_independent_handshake_converts_large_skew_and_preserves_old_click(self):
        _, status = self.calibrate()
        self.assertTrue(status['ready'])
        self.assertAlmostEqual(status['offset_seconds'], -120., places=6)
        self.assertAlmostEqual(status['uncertainty_seconds'], .012, places=6)
        current, uncertainty = self.clock.translate(self.time.ros+120000000000, self.time.ros)
        self.assertEqual(current, self.time.ros)
        self.assertEqual(uncertainty, 12000000)
        old, _ = self.clock.translate(self.time.ros+100000000000, self.time.ros)
        self.assertEqual(self.time.ros-old, 20000000000)

    def test_nonce_is_one_use_and_not_shared_across_process_sessions(self):
        challenge, _ = self.calibrate()
        with self.assertRaisesRegex(ValueError, '已使用'):
            self.clock.calibrate(challenge['nonce'], self.time.ros//1000000)
        other = MODULE.OperatorClock(lambda: self.time.ros, lambda: self.time.mono)
        try:
            with self.assertRaisesRegex(ValueError, '已使用'):
                other.calibrate(self.clock.challenge()['nonce'], self.time.ros//1000000)
        finally:
            other.close()

    def test_slow_nonce_and_invalid_client_clock_rejected(self):
        nonce = self.clock.challenge()['nonce']
        self.time.advance(1.1)
        with self.assertRaisesRegex(ValueError, '网络延迟'):
            self.clock.calibrate(nonce, self.time.ros//1000000)
        for value in (True, -1, '123', float('nan'), 1.5):
            nonce = self.clock.challenge()['nonce']
            with self.assertRaisesRegex(ValueError, '格式无效'):
                self.clock.calibrate(nonce, value)

    def test_uncertain_clock_measurement_never_reports_success(self):
        nonce = self.clock.challenge()['nonce']
        self.time.advance(.1, ros_seconds=.2)
        with self.assertRaisesRegex(ValueError, '不确定度'):
            self.clock.calibrate(nonce, self.time.ros//1000000)
        self.assertFalse(self.clock.is_ready())

    def test_asymmetric_wifi_delay_stays_inside_click_future_window(self):
        nonce = self.clock.challenge()['nonce']
        self.time.advance(.001)
        client_ms = round(self.time.ros/1e6+120000)
        self.time.advance(.079)
        result = self.clock.calibrate(nonce, client_ms)
        self.assertTrue(result['ready'])
        corrected, uncertainty = self.clock.translate(self.time.ros+120000000000, self.time.ros)
        self.assertGreaterEqual((self.time.ros-corrected-uncertainty)*1e-9, -.1)
        nonce = self.clock.challenge()['nonce']
        self.time.advance(.1)
        with self.assertRaisesRegex(ValueError, '不确定度'):
            self.clock.calibrate(nonce, self.time.ros//1000000)

    def test_ros_jump_invalidates_calibration_and_pending_nonces(self):
        self.calibrate()
        nonce = self.clock.challenge()['nonce']
        self.time.advance(.1, ros_seconds=.5)
        with self.assertRaisesRegex(ValueError, '时钟发生变化'):
            self.clock.translate(self.time.ros, self.time.ros)
        self.assertFalse(self.clock.status()['ready'])
        with self.assertRaisesRegex(ValueError, '已使用'):
            self.clock.calibrate(nonce, self.time.ros//1000000)

    def test_ros_jump_during_challenge_and_ttl_rejected(self):
        nonce = self.clock.challenge()['nonce']
        self.time.advance(.05, ros_seconds=.4)
        with self.assertRaisesRegex(ValueError, '时钟发生变化'):
            self.clock.calibrate(nonce, self.time.ros//1000000)
        self.calibrate()
        self.time.advance(MODULE.OperatorClock.TTL+1)
        self.assertFalse(self.clock.is_ready())
        self.assertIn('过期', self.clock.status()['reason'])

    def request(self, method, path, body=None, origin=None):
        connection = http.client.HTTPConnection(*self.address, timeout=2.)
        headers = {'Content-Type': 'application/json'}
        if origin is not None:
            headers['Origin'] = origin
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        status = response.status
        connection.close()
        return status, data

    def test_http_page_handshake_origin_bounds_and_replay(self):
        self.address = self.clock.start(host='127.0.0.1', port=0)
        origin = 'http://%s:%s' % self.address
        status, page = self.request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'Date.now()', page)
        status, response = self.request('GET', '/challenge')
        self.assertEqual(status, 200)
        nonce = json.loads(response)['nonce']
        payload = json.dumps({'nonce': nonce, 'client_time_ms': self.time.ros//1000000+120000})
        self.assertEqual(self.request('POST', '/calibrate', payload, 'http://unrelated.invalid')[0], 403)
        self.assertEqual(self.request('POST', '/calibrate', payload)[0], 403)
        status, response = self.request('POST', '/calibrate', payload, origin)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(response)['ready'])
        self.assertEqual(self.request('POST', '/calibrate', payload, origin)[0], 400)
        self.assertEqual(self.request('POST', '/calibrate', ' '*2049, origin)[0], 400)
        self.assertEqual(self.request('GET', '/unrelated')[0], 404)

    @unittest.skipUnless(shutil.which('node'), 'Node is not available')
    def test_browser_page_javascript_and_automatic_handshake(self):
        script = re.search(r'<script>(.*?)</script>', MODULE.PAGE.decode(), re.S).group(1)
        runner = r'''
const vm=require('vm'), assert=require('assert'), fs=require('fs');
const script=fs.readFileSync(0,'utf8');
new vm.Script(script);
const elements={state:{style:{}},detail:{},retry:{}};
const requests=[];
let interval;
const context={document:{getElementById:id=>elements[id]},Date,Error,JSON,String,
  setInterval:(callback,ms)=>{interval={callback,ms};},
  fetch:async(path,options)=>{
    requests.push({path,options});
    if(path==='/challenge')return {ok:true,json:async()=>({nonce:'one-use'})};
    assert.equal(path,'/calibrate');
    const body=JSON.parse(options.body);
    assert.equal(body.nonce,'one-use');
    assert.equal(typeof body.client_time_ms,'number');
    assert.ok(Math.abs(body.client_time_ms-Date.now())<1000);
    return {ok:true,json:async()=>({ready:true,offset_seconds:-120,uncertainty_seconds:.01})};
  }};
vm.runInNewContext(script,context);
setImmediate(()=>{
  assert.equal(requests.length,2);
  assert.match(elements.state.textContent,/校准成功/);
  assert.match(elements.detail.textContent,/-120.000/);
  assert.equal(typeof elements.retry.onclick,'function');
  assert.equal(interval.ms,30000);
  console.log('Browser calibration script executes and performs explicit handshake');
});
'''
        result = subprocess.run(['node', '-e', runner], input=script, text=True,
                                capture_output=True, timeout=5.)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('performs explicit handshake', result.stdout)


if __name__ == '__main__':
    unittest.main()
