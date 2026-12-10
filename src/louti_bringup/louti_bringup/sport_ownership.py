"""Observe Go2 sport writers without treating anonymous DDS discovery as control.

Bare DDS endpoints have no ROS node identity. They are never whitelisted as
trusted controllers: only a stable, quiet graph and observed read-only traffic
are compatible with arming. Any external mutation/unknown API requires an
explicit later rearm after a quiet period. This is coordination, not DDS auth.
"""
import math
from collections.abc import Sequence


NATIVE_NODE_NAME = '_CREATED_BY_BARE_DDS_APP_'
# Unitree SDK2 official include/unitree/robot/internal/internal_api.hpp:
# 1=GetApiVersion, 2=Noop. go2/sport/sport_api.hpp: 2055=AutoRecoveryGet.
# Lease apply/renewal (101/102), StopMove and ALL unknown IDs are conflicts.
READ_ONLY_API_IDS = frozenset((1, 2, 2055))


def gid_bytes(value):
    """Compare DDS GUIDs; RMW may pad a 16-byte GUID to 24 bytes."""
    try:
        raw = bytes(value)
    except (TypeError, ValueError):
        return None
    if len(raw) not in (16, 24) or not any(raw):
        return None
    return raw.ljust(24, b'\x00')


def request_fingerprint(message):
    """All ROS Request fields, including identity, lease, policy and binary.

    ROS 2 Humble rclpy omits publisher GID and passes only the message to its
    callback. A unique outbound request is correlated once, never by API ID or
    claimed node name alone. Field reflection avoids depending on IDL changes.
    """
    fields = getattr(message, 'get_fields_and_field_types', None)
    if callable(fields):
        return tuple((name, request_fingerprint(getattr(message, name))) for name in sorted(fields()))
    if type(message) in (str, bool, int):
        return message
    if type(message) is float and math.isfinite(message):
        return message
    if isinstance(message, Sequence):
        return tuple(request_fingerprint(value) for value in message)
    raise ValueError('unsupported sport Request field')


class SportOwnership:
    QUIET_SEC = 2.0

    def __init__(self, now):
        self.own_gid = None
        self.native_gids = frozenset()
        self.graph_signature = None
        self.graph_since = now
        self.graph_reason = 'sport API graph discovery pending'
        self.last_conflict_at = -math.inf
        self.last_conflict = ''
        self.external_requests = 0
        self.read_only_requests = 0
        self.named_writers = 0
        self.own_requests = {}

    def remember_own(self, fingerprint, now):
        self._expire_own(now)
        if self.own_gid is None or fingerprint is None:
            raise ValueError('sport writer must be identified before publishing')
        if len(self.own_requests) >= 128:
            raise ValueError('sport API loopback observation stalled')
        self.own_requests[fingerprint] = now + 1.0

    def _expire_own(self, now):
        self.own_requests = {fp: expiry for fp, expiry in self.own_requests.items() if now <= expiry}

    def _reject_graph(self, reason, now):
        self.graph_reason = reason
        self.graph_signature = None
        self.graph_since = now
        return self.blocking_reason(now)

    def update_graph(self, writers, own, now):
        own_writers = [w for w in writers if (w.node_name, w.node_namespace) == own]
        self.named_writers = sum(w.node_name != NATIVE_NODE_NAME for w in writers)
        if len(own_writers) != 1:
            return self._reject_graph('sport API must have exactly one identified gate writer', now)
        own_gid = gid_bytes(own_writers[0].endpoint_gid)
        if own_gid is None:
            return self._reject_graph('cannot identify own sport API publisher GID', now)
        self.own_gid = own_gid
        native = []
        for writer in writers:
            gid = gid_bytes(writer.endpoint_gid)
            if gid is None:
                return self._reject_graph('sport API writer has an invalid publisher GID', now)
            if writer is own_writers[0]:
                continue
            if writer.node_name != NATIVE_NODE_NAME:
                return self._reject_graph('another ROS sport API publisher owns the output: ' + writer.node_name, now)
            native.append(gid)
        if len(set(native)) != len(native) or own_gid in native:
            return self._reject_graph('duplicate sport API publisher GID', now)
        signature = (own_gid, frozenset(native))
        if signature != self.graph_signature:
            self.graph_signature = signature
            self.graph_since = now
        self.native_gids = signature[1]
        self.graph_reason = ''
        return self.blocking_reason(now)

    def observe(self, publisher_gid, api_id, now, fingerprint=None):
        self._expire_own(now)
        gid = gid_bytes(publisher_gid)
        # If a newer rclpy exposes a GID, a foreign writer cannot consume an
        # own-request token. Humble uses exact one-use message correlation.
        if fingerprint is not None and fingerprint in self.own_requests and (gid is None or gid == self.own_gid):
            del self.own_requests[fingerprint]
            return ''
        self.external_requests += 1
        if type(api_id) is int and api_id in READ_ONLY_API_IDS:
            self.read_only_requests += 1
            return ''
        if gid is not None and gid != self.own_gid and gid not in self.native_gids:
            reason = 'sport API request came from an undiscovered or competing publisher'
        else:
            reason = f'external sport API control request api_id={api_id}; release the other controller'
        self.last_conflict_at = now
        self.last_conflict = reason
        return reason

    def blocking_reason(self, now):
        if self.graph_reason:
            return self.graph_reason
        if now < self.graph_since or now < self.last_conflict_at:
            return 'sport API observation clock moved backwards'
        if now - self.last_conflict_at < self.QUIET_SEC:
            return self.last_conflict
        if now - self.graph_since < self.QUIET_SEC:
            return 'observing sport API writers; waiting for 2 seconds without external control'
        return ''

    def status(self):
        return {'named_writers': self.named_writers,
                'native_writers': len(self.native_gids),
                'external_requests': self.external_requests,
                'read_only_requests': self.read_only_requests,
                'own_request_correlation': 'all_fields_once_with_1s_expiry',
                'last_external_conflict': self.last_conflict}
