class VBLError(Exception):
    """Base error for public VBL interfaces."""


class ValidationError(VBLError):
    pass


class ConflictError(VBLError):
    pass


class EventGap(VBLError):
    pass


class CapacityError(VBLError):
    pass


class CapabilityError(VBLError):
    pass


class PlanRejected(VBLError):
    """A policy or convenience command submitted an invalid plan."""


class NoProgress(VBLError):
    pass
