#include <iostream>
#include "mnistData.h"
#include "model.h"
#include <vector>

struct Dataset {
    std::vector<std::vector<double>> X;
    std::vector<std::vector<double>> Y;
};

Dataset filterZerosOnes(const MNISTDataset& mnist) {
    Dataset data;
    size_t image_size = mnist.rows * mnist.cols;

    for (size_t i = 0; i < mnist.num_images; ++i) {
        uint8_t label = mnist.labels[i];
        if (label == 0 || label == 1) {
            // extract flattened image
            std::vector<double> input(image_size);
            for (size_t j = 0; j < image_size; ++j)
                input[j] = mnist.images[i * image_size + j]; // already normalized

            data.X.push_back(input);

            std::vector<double> target(1);
            target[0] = (label == 1) ? 1.0 : 0.0;
            data.Y.push_back(target);
        }
    }

    return data;
}


int main() {

    // extract training data from mnist database ----------------------------------------------
    MNISTDataset train = loadMNIST("train-images.idx3-ubyte", "train-labels.idx1-ubyte");

    std::cout << "Loaded " << train.num_images << " images of size "
        << train.rows << "x" << train.cols << std::endl;
    std::cout << "First label: " << (int)train.labels[0] << std::endl;
    std::cout << "First 10 pixels of first image (normalized): ";
    for (int i = 0; i < 10; ++i) std::cout << train.images[i] << " ";
    cout << endl;
    // ----------------------------------------------------------------------------------------

    Dataset filteredTrain = filterZerosOnes(train);

    Model test({ 784, 64, 1 }, 0.01);

    test.train(filteredTrain.X, filteredTrain.Y, 4000);

    MNISTDataset validate = loadMNIST("t10k-images.idx3-ubyte", "t10k-labels.idx1-ubyte");
    Dataset filteredValidate = filterZerosOnes(validate);

    for (int i = 0; i < 10; ++i) {
        cout << "Models Prediction: ";
        auto prediction = test.predict(filteredValidate.X[i], test.sigmoid);
        for (auto& c : prediction) cout << c << " ";
        cout << endl;

        cout << "Correct result: ";
        for (auto& y : filteredValidate.Y[i]) cout << y << " ";
        cout << endl;
    }   

}
