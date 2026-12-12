"""
Algorithm registry. The UI and experiment runner read from REGISTRY,
so registering a class here is the only step needed to add it to the app.
"""
from .aco import ACO
from .random_search import RandomSearch
# from .sma import SMA          # <- SMA teammate: uncomment when sma.py works

REGISTRY = {
    ACO.NAME: ACO,
    # SMA.NAME: SMA,            # <- and this line
    RandomSearch.NAME: RandomSearch,
}
