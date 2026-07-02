#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>
#include <string>
#include <filesystem>
#include <algorithm>
#include <random>

using namespace std;
namespace fs = std::filesystem;

struct ImageInfo
{
    string path;
    int label;
};

int main()
{

    string csvPath = "Leaves/all.csv";
    string imageFolder = "Leaves";
    string outputFolder = "dataset_split";

    vector<int> selectedClasses =
        {
            1, 3, 9, 11, 17, 19, 25};

    vector<ImageInfo> dataset;
    ifstream file(csvPath);
    if (!file.is_open())
    {
        cout << "No se pudo abrir CSV" << endl;
        return -1;
    }

    string line;
    getline(file, line); // quitar encabezado

    while (getline(file, line))
    {
        stringstream ss(line);
        string count;
        string id;
        string y;

        getline(ss, count, ',');
        getline(ss, id, ',');
        getline(ss, y, ',');

        int label = stoi(y);
        if (find(selectedClasses.begin(),
                 selectedClasses.end(),
                 label) != selectedClasses.end())
        {

            dataset.push_back(
                {imageFolder + "/" + id,
                 label});
        }
    }

    file.close();
    cout << "Imagenes seleccionadas: " << dataset.size() << endl;

    // agrupar por clase
    map<int, vector<ImageInfo>> classes;
    for (auto img : dataset)
    {
        classes[img.label].push_back(img);
    }

    // semilla fija para repetir resultados
    mt19937 gen(12345);
    for (auto &grupo : classes)
    {
        int clase = grupo.first;
        auto images = grupo.second;
        shuffle(images.begin(), images.end(), gen);

        int trainSize = images.size() * 0.8;

        cout << "\nClase " << clase << endl;
        cout << "Train: " << trainSize << endl;
        cout << "Test: " << images.size() - trainSize << endl;

        // crear carpetas
        string trainPath = outputFolder + "/train/class_" + to_string(clase);
        string testPath = outputFolder + "/test/class_" + to_string(clase);

        fs::create_directories(trainPath);
        fs::create_directories(testPath);

        // copiar train
        for (int i = 0; i < trainSize; i++)
        {
            fs::copy_file(
                images[i].path,
                trainPath + "/" +
                    fs::path(images[i].path).filename().string(),
                fs::copy_options::overwrite_existing);
        }

        // copiar test
        for (int i = trainSize; i < images.size(); i++)
        {
            fs::copy_file(
                images[i].path,
                testPath + "/" +
                    fs::path(images[i].path).filename().string(),
                fs::copy_options::overwrite_existing);
        }
    }
    

    cout << "\nDataset preparado correctamente\n";
    return 0;
}