#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include "model.h"
using namespace std;

// --------------- constructor ---------------
Model::Model(const vector<int>& layerSizes, double learningRate) 
	: layers(layerSizes), lr(learningRate) {

	L = layers.size(); // total number of layers

	// generate a random number generatior
	mt19937 gen(random_device{}());
	// generate an uniform number distribution to choose randomly from
	uniform_real_distribution<double> dist(-0.5, 0.5);

	// loop between the layers?
	for (size_t l = 0; l < L - 1; ++l) {

		//add new elements to weight vector and update them with a random number
		weights.push_back(vector<double>(layers[l] * layers[l + 1]));
		for (double& w : weights.back()) w = dist(gen);

		//add new elements to bias vector and update them with a random number
		biases.push_back(vector<double>(layers[l + 1]));
		for (double& b : biases.back()) b = dist(gen);
	}

	activations.resize(L);
	deltas.resize(L);
	dWeights.resize(L - 1);
	dBiases.resize(L - 1);

	for (size_t l = 0; l < L; ++l) {
		activations[l].resize(layers[l]);    // one vector per layer
		deltas[l].resize(layers[l]);         // same shape as activations
		if (l < L - 1) {
			dWeights[l].resize(layers[l] * layers[l + 1]);
			dBiases[l].resize(layers[l + 1]);
		}
	}

}

// --------------- train ---------------
void Model::train(const vector<vector<double>>& inputs, const vector<vector<double>>& targets, const int trainingsteps) {
	for (size_t step = 0; step < trainingsteps; ++step) {

		size_t idx = step % inputs.size(); //loops through the inputs again if trainingsteps > inputs

		backpropagation(inputs[idx], targets[idx], sigmoid, Dsigmoid, DbinaryCrossEntropy);

		if (step % 100 == 0) { //every 100th step
			auto prediction = predict(inputs[idx], sigmoid);
			double loss = binaryCrossEntropy(prediction, targets[idx]);

			cout << "Step " << step << " loss: " << loss << endl;
		}
	}
}

// --------------- activation functions ---------------
double Model::sigmoid(double x) {
	return 1.0 / (1.0 + exp(-x));
}

double Model::Dsigmoid(double a) {
	return a * (1.0 - a);
}

// --------------- forward ---------------
vector<double> Model::predict(const vector<double>& input, double (*activationFunction)(double)) {

	vector<double> activations = input;

	for (size_t l = 0; l < layers.size() - 1; ++l) {
		vector<double> newActivations(layers[l + 1], 0.0);

		for (size_t j = 0; j < layers[l + 1]; ++j) {
			double sum = biases[l][j];
			for (size_t i = 0; i < layers[l]; ++i) {
				sum += weights[l][i * layers[l + 1] + j] * activations[i];
			}
			newActivations[j] = activationFunction(sum);
		}

		activations = move(newActivations); // avoids copying
	}
	return activations;
}

void Model::forwardPass(const vector<double>& input, double (*activationFunction)(double)) {

	activations[0] = input;

	for (size_t l = 0; l < L - 1; ++l) {
		for (size_t j = 0; j < layers[l + 1]; ++j) {
			double sum = biases[l][j];
			for (size_t i = 0; i < layers[l]; ++i) {
				sum += weights[l][i * layers[l + 1] + j] * activations[l][i];
			}
			activations[l + 1][j] = activationFunction(sum);
		}
	}
}

// --------------- Cost functions ---------------
double Model::binaryCrossEntropy(const vector<double>& prediction, const vector<double>& target) {
	const double eps = 1e-15;
	double sum = 0.0;
	for (size_t i = 0; i < prediction.size(); ++i) {
		double p = max(eps, min(1.0 - eps, prediction[i])); // clamp to (eps, 1-eps)
		sum += target[i] * log(p) + (1.0 - target[i]) * log(1.0 - p);
	}
	return (-1.0 / prediction.size()) * sum;
}

double Model::DbinaryCrossEntropy(const double prediction, const double target) {
	const double eps = 1e-15;
	double p = max(eps, min(1.0 - eps, prediction));
	return (p - target) / (p * (1.0 - p));
}

double Model::categoricalCrossEntropy() {
	return 0.0;
}

// --------------- back ---------------
void Model::backpropagation(const vector<double>& input, const vector<double>& target, 
	double (*activationFunc)(double), double (*DactivationFunc)(double), double (*DcostFunc)(double, double)) {

	//forward pass
	
	forwardPass(input, activationFunc);

	//last layer deltas
	for (size_t i = 0; i < layers[L - 1]; ++i) {
		double dCda = DcostFunc(activations[L - 1][i], target[i]);
		double dadz = DactivationFunc(activations[L - 1][i]);
		deltas[L - 1][i] = dCda * dadz;
	}

	//backpropagate through hidden layers
	for (int l = (int)L - 2; l > 0; --l) {
		for (size_t i = 0; i < layers[l]; ++i) {
			double sum = 0;
			for (size_t j = 0; j < layers[l + 1]; ++j) {
				sum += weights[l][i * layers[l + 1] + j] * deltas[l + 1][j];
			}
			deltas[l][i] = DactivationFunc(activations[l][i]) * sum;
		}
	}

	//compute gradients
	for (size_t l = 0; l < L - 1; ++l) {
		for (size_t i = 0; i < layers[l]; ++i) {
			for (size_t j = 0; j < layers[l + 1]; ++j) {
				dWeights[l][i * layers[l + 1] + j] = activations[l][i] * deltas[l + 1][j];
			}
		}
		for (size_t j = 0; j < layers[l + 1]; ++j)
			dBiases[l][j] = deltas[l + 1][j];
	}

	//update weights and biases
	for (size_t l = 0; l < L - 1; ++l) {
		for (size_t i = 0; i < weights[l].size(); ++i) {
			weights[l][i] -= lr * dWeights[l][i];
		}
		for (size_t i = 0; i < biases[l].size(); ++i) {
			biases[l][i] -= lr * dBiases[l][i];
		}
	}
}
