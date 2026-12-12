import numpy as np
import pytest

from PyFixedReps import BaseRepresentation


class NoEncode(BaseRepresentation):
    def features(self):
        return 2


class NoFeatures(BaseRepresentation):
    def encode(self, s):
        return np.asarray(s, dtype=np.float64)


class Identity(BaseRepresentation):
    def features(self):
        return 2

    def encode(self, s):
        return np.asarray(s, dtype=np.float64)


class TestContract:
    @pytest.mark.parametrize('cls', [NoEncode, NoFeatures])
    def test_subclass_missing_a_contract_method_cannot_be_instantiated(self, cls: type[BaseRepresentation]):
        """Both features and encode are required: without either, the representation cannot be built."""
        with pytest.raises(TypeError):
            cls()

    def test_subclass_with_both_methods_instantiates(self):
        """A subclass that implements features and encode can be constructed and used."""
        rep = Identity()

        assert rep.features() == 2
        assert np.array_equal(rep.encode([0.5, 0.25]), [0.5, 0.25])
