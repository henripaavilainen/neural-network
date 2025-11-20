#pragma once

using namespace std;

#include <vector>

using namespace std;

class Model {

private:
	vector<int> layers;
	vector<vector<double>> weights;
	vector<vector<double>> biases;
	double lr;

	vector<vector<double>> activations;
	vector<vector<double>> deltas;
	vector<vector<double>> dWeights;
	vector<vector<double>> dBiases;
	size_t L;

public:

	Model(const vector<int>& layerSizes, double learningRate);


	void train(const vector<vector<double>>& inputs, const vector<vector<double>>& targets, const int trainingsteps);

	vector<double> predict(const vector<double>& input, double (*activationFunction)(double));

	static double sigmoid(double x);

private:

	static double Dsigmoid(double a);

	void forwardPass(const vector<double>& input, double (*activationFunction)(double));

	double binaryCrossEntropy(const vector<double>& prediction, const vector<double>& target);

	static double DbinaryCrossEntropy(const double prediction, const double target);

	double categoricalCrossEntropy();

	void backpropagation(const vector<double>& input, const vector<double>& target,
		double (*activationFunc)(double), double (*DactivationFunc)(double), double (*DcostFunc)(double, double));

};

