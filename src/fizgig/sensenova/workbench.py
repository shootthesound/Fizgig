"""SenseNova workbench: prompt travel blends the two prompts' predictions."""
from fizgig.families.workbench import WorkbenchEngine


class SenseNovaWorkbenchEngine(WorkbenchEngine):
    @staticmethod
    def interp_waypoints(vecs, t, mode="lerp"):
        """Return waypoints and position for prediction blending instead of interpolating conditioning."""
        return {"_travel_waypoints": vecs, "_travel_t": float(t)}
