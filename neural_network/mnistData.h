#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <fstream>
#include <stdexcept>

struct MNISTDataset {
    std::vector<float> images;   // flattened: num_images * rows * cols, normalized [0,1]
    std::vector<uint8_t> labels; // 1 byte per label
    size_t num_images = 0;
    size_t rows = 0;
    size_t cols = 0;
};

// Helper to read big-endian unsigned 32-bit int
inline uint32_t readBigEndianUInt32(std::ifstream& f) {
    uint32_t result = 0;
    unsigned char bytes[4];
    f.read(reinterpret_cast<char*>(bytes), 4);
    result = (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
    return result;
}

// Load MNIST dataset from IDX files
inline MNISTDataset loadMNIST(const std::string& image_file, const std::string& label_file) {
    MNISTDataset dataset;

    // --- Load labels ---
    std::ifstream lbl(label_file, std::ios::binary);
    if (!lbl.is_open()) throw std::runtime_error("Cannot open label file");
    uint32_t magic = readBigEndianUInt32(lbl);
    if (magic != 2049) throw std::runtime_error("Invalid label file magic number");
    dataset.num_images = readBigEndianUInt32(lbl);
    dataset.labels.resize(dataset.num_images);
    lbl.read(reinterpret_cast<char*>(dataset.labels.data()), dataset.num_images);
    lbl.close();

    // --- Load images ---
    std::ifstream img(image_file, std::ios::binary);
    if (!img.is_open()) throw std::runtime_error("Cannot open image file");
    magic = readBigEndianUInt32(img);
    if (magic != 2051) throw std::runtime_error("Invalid image file magic number");
    uint32_t num_images_file = readBigEndianUInt32(img);
    dataset.rows = readBigEndianUInt32(img);
    dataset.cols = readBigEndianUInt32(img);

    if (num_images_file != dataset.num_images)
        throw std::runtime_error("Number of images does not match labels!");

    std::vector<uint8_t> buffer(dataset.num_images * dataset.rows * dataset.cols);
    img.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
    img.close();

    // --- Normalize to [0,1] ---
    dataset.images.resize(buffer.size());
    for (size_t i = 0; i < buffer.size(); ++i)
        dataset.images[i] = buffer[i] / 255.0f;

    return dataset;
}
