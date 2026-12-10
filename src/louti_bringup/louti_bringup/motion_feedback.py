"""Bounded diagnostics for this gate's own requests, never a motion permission."""
from collections import OrderedDict


class MotionFeedback:
    def __init__(self):
        self.pending = OrderedDict()
        self.sent_count = 0
        self.last_sent = self.last_response = None

    def sent(self, request_id, api_id, command, now):
        self.sent_count += 1
        self.pending[request_id] = (api_id, now)
        while len(self.pending) > 256:
            self.pending.popitem(last=False)
        self.last_sent = (api_id, tuple(command), now)

    def response(self, request_id, api_id, code, now):
        expected = self.pending.get(request_id)
        if expected is None or expected[0] != api_id or not 0 <= now-expected[1] <= 5.:
            return False
        del self.pending[request_id]
        self.last_response = (api_id, code, now)
        return True

    def status(self, now):
        sent, reply = self.last_sent, self.last_response
        return dict(api_sent_count=self.sent_count,
                    api_sent_id=sent[0] if sent else None,
                    api_sent_command=list(sent[1]) if sent else None,
                    api_sent_age_sec=now-sent[2] if sent else None,
                    api_response_id=reply[0] if reply else None,
                    api_response_code=reply[1] if reply else None,
                    api_response_age_sec=now-reply[2] if reply else None)
