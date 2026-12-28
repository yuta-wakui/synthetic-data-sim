"""Machine learning models with scikit-learn default hyperparameters.

Only random_state is set, for reproducibility, and max_iter of LR and NN is
raised from the default (100 and 200) to MAX_ITER so that they converge.
No other setting is changed.
"""

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


MAX_ITER = 5000


def make_model(name: str, random_state: int) -> ClassifierMixin:
    """Return a new, unfitted model."""

    factories = {
        "LR": lambda: LogisticRegression(random_state=random_state, max_iter=MAX_ITER),
        "DT": lambda: DecisionTreeClassifier(random_state=random_state),
        "RF": lambda: RandomForestClassifier(random_state=random_state),
        "SVM": lambda: SVC(random_state=random_state),
        "KNN": lambda: KNeighborsClassifier(),
        "NN": lambda: MLPClassifier(random_state=random_state, max_iter=MAX_ITER),
        "NB": lambda: GaussianNB(),
    }

    if name not in factories:
        raise KeyError(f"Unknown model: {name}. Available: {list(factories)}")

    return factories[name]()
