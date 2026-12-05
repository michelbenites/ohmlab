import shutil
from pathlib import Path

import pytest

WORK = Path(__file__).parent / ".work"


@pytest.fixture
def workdir(request):
    # test files stay inside the project folder and are removed after
    path = WORK / request.node.name.replace("[", "_").replace("]", "")
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)
    if WORK.exists() and not any(WORK.iterdir()):
        WORK.rmdir()
