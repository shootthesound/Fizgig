"""SenseNova workbench: prediction-blended prompt travel and Turbo recipe lock."""
from fizgig.families.workbench import WorkbenchEngine


class SenseNovaWorkbenchEngine(WorkbenchEngine):
    @staticmethod
    def interp_waypoints(vecs, t, mode="lerp"):
        """Return waypoints and position for prediction blending instead of interpolating conditioning."""
        return {"_travel_waypoints": vecs, "_travel_t": float(t)}

    def _sampling(self):
        steps, cfg, sigmas, options = super()._sampling()
        if self.speed is not None:
            s = self.speed.settings
            return s.steps, s.cfg, s.sigmas, s.options
        return steps, cfg, sigmas, options

    def _repair_flat(self, state, blended):
        """Bake the overall load scale into the repaired file and report use_at=1."""
        return state.copy(), 1.0
