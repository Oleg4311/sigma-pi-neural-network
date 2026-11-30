import numpy as np

from sigma_pi_example import SigmaPiNetwork, SigmaPiNeuron


def test_neuron_uses_inputs_and_pairwise_products():
    neuron = SigmaPiNeuron(3)
    assert neuron.num_terms == 6
    neuron.weights = np.array([0.0, 0.0, 0.0, 1.0, 10.0, 100.0])
    neuron.bias = 0.0
    # pairwise products of (1, 2, 3) are 2, 3, 6
    assert np.isclose(neuron.forward(np.array([1.0, 2.0, 3.0])), neuron.sigmoid(632.0))
    neuron.weights = np.array([1.0, 0.0, 0.0, -0.5, 0.0, 0.0])
    assert np.isclose(neuron.forward(np.array([1.0, 2.0, 3.0])), 0.5)


def test_network_output_shape_and_range():
    output = SigmaPiNetwork([2, 4, 1]).forward(np.array([0.5, -0.5]))
    assert output.shape == (1,)
    assert 0.0 <= output[0] <= 1.0
