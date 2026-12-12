import abc

import numpy.typing as npt


class BaseRepresentation(abc.ABC):
    @abc.abstractmethod
    def features(self):
        raise NotImplementedError

    @abc.abstractmethod
    def encode(self, s: npt.ArrayLike):
        raise NotImplementedError
