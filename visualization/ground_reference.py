"""One fixed display-only floor per mapping session; never changes source poses."""
import json
from pathlib import Path
from uuid import UUID

import numpy as np


class GroundReference:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.session = self.z = self.method = None

    def set_session(self, session):
        session = str(UUID(session))
        if session == self.session:
            return
        self.session, self.z, self.method = session, None, None
        path = self.directory / (session + '.json')
        if path.exists():
            data = json.loads(path.read_text())
            z = float(data['ground_world_z'])
            if data['session'] != session or not np.isfinite(z):
                raise ValueError('Invalid saved display ground reference')
            self.z, self.method = z, str(data['method'])

    def observe(self, world_body, vertices, points):
        if self.session is None or self.z is not None:
            return
        # Farm native_model.startup_floor convention, including initial tilt.
        # Keep world X/Y and gravity axes; translate only the display Z origin.
        floor = float(world_body[2, 3] + np.min(vertices @ world_body[2, :3]))
        method = 'initial standing mesh sole'
        # A local floor patch can sit slightly below the fixed standing mesh.
        # Use the dominant height band close to the feet, not the map minimum
        # (a reflection or a lower stair must not move the entire reference).
        xyz = points[:, :3]
        radius = np.linalg.norm(xyz[:, :2] - world_body[:2, 3], axis=1)
        local = xyz[(radius > .45) & (radius < 2.) &
                    (np.abs(xyz[:, 2] - floor) < .12)]
        if len(local) >= 100:
            bins = np.floor((local[:, 2] - floor + .12) / .04).astype(int)
            band = int(np.argmax(np.bincount(bins, minlength=6)))
            patch = local[bins == band]
            # Reject narrow wall/edge returns posing as a horizontal floor.
            coverage = len(np.unique(np.floor(patch[:, :2] / .15), axis=0))
            if len(patch) >= 100 and coverage >= 20:
                eigenvalues, axes = np.linalg.eigh(np.cov(patch.T))
                if eigenvalues[1] > .01 and abs(axes[2, 0]) > .95:
                    floor = min(floor, float(np.quantile(patch[:, 2], .05)))
                    method = 'initial mesh sole and nearby measured floor band'
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (self.session + '.json')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'session': self.session,
            'ground_world_z': floor, 'method': method}) + '\n')
        temporary.replace(path)
        self.z, self.method = floor, method
