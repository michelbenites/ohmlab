import difflib


def suggest(name, choices):
    close = difflib.get_close_matches(name, list(choices), n=1, cutoff=0.6)
    return f", did you mean '{close[0]}'?" if close else ""


class OhmlabError(Exception):
    pass


class NetlistError(OhmlabError):
    def __init__(self, message, line=None):
        self.message = message
        self.line = line
        super().__init__(message)

    def __str__(self):
        if self.line is None:
            return self.message
        return f"line {self.line}: {self.message}"


class SolverError(OhmlabError):
    pass


class ConvergenceError(SolverError):
    pass
