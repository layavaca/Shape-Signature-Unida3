#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <string>
#include <iomanip>
#include <map>
#include <filesystem>

using namespace std;
using namespace cv;
namespace fs = filesystem;

// =============================
// ESTRUCTURA
// =============================

struct Sample
{
    int label;
    vector<float> descriptor;
};

// =============================
// DISTANCIA
// =============================

float euclideanDistance(const vector<float> &a, const vector<float> &b)
{
    if (a.size() != b.size())
        return 999999;
    float sum = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        float d = a[i] - b[i];
        sum += d * d;
    }

    return sqrt(sum);
}

// =============================
// CARGAR CSV TRAIN
// =============================

vector<Sample> loadDatabase(string file)
{

    vector<Sample> data;
    ifstream csv(file);
    if (!csv.is_open())
    {
        cout << "No se pudo abrir " << file << endl;
        return data;
    }

    string line;
    getline(csv, line);
    while (getline(csv, line))
    {
        if (line.empty())
            continue;
        stringstream ss(line);
        string item;
        getline(ss, item, ',');
        getline(ss, item, ',');

        Sample s;
        s.label = stoi(item);
        while (getline(ss, item, ','))
        {
            s.descriptor.push_back(stof(item));
        }
        data.push_back(s);
    }
    return data;
}
vector<Point2f> resampleContour(const vector<Point> &contour, int N)
{
    vector<Point2f> result;
    double perimeter = arcLength(contour, true);
    double step = perimeter / N;
    double distance = 0;

    vector<Point2f> c2f(contour.begin(), contour.end());

    c2f.push_back(c2f[0]);
    result.push_back(c2f[0]);

    int i = 0;
    while (result.size() < N && i < c2f.size() - 1)
    {
        double d = norm(c2f[i + 1] - c2f[i]);
        if (distance + d >= step)
        {
            double t = (step - distance) / d;
            Point2f p = c2f[i] + t * (c2f[i + 1] - c2f[i]);
            result.push_back(p);
            c2f[i] = p;
            distance = 0;
        }
        else
        {
            distance += d;
            i++;
        }
    }

    while (result.size() < N)
        result.push_back(c2f.back());
    return result;
}

// =============================
// PROCESAR IMAGEN
// =============================
// PEGAMOS AQUÍ TU processImage()
// DEBE DEVOLVER VECTOR<float>
// =============================

vector<float> processImage(string path)
{
    Mat img = imread(path);
    if (img.empty())
        return {};

    resize(img, img, Size(500, 500), 0, 0, INTER_AREA);

    Mat gray;
    cvtColor(img, gray, COLOR_BGR2GRAY);

    Mat blurImg;
    GaussianBlur(gray, blurImg, Size(5, 5), 0);

    Mat binary;
    adaptiveThreshold(blurImg, binary, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 21, 5);

    vector<vector<Point>> contours;
    findContours(binary, contours, RETR_EXTERNAL, CHAIN_APPROX_NONE);

    if (contours.empty())
        return {};

    int index = 0;
    double maxArea = 0;
    for (int i = 0; i < contours.size(); i++)
    {
        double area = contourArea(contours[i]);
        if (area > maxArea)
        {
            maxArea = area;
            index = i;
        }
    }

    vector<Point2f> points = resampleContour(contours[index], 256);
    Moments M = moments(points);
    double xc = M.m10 / M.m00;
    double yc = M.m01 / M.m00;

    Mat complexInput(256, 1, CV_32FC2);
    for (int i = 0; i < 256; i++)
    {
        complexInput.at<Vec2f>(i)[0] = points[i].x - xc;
        complexInput.at<Vec2f>(i)[1] = points[i].y - yc;
    }

    Mat fftResult;
    dft(complexInput, fftResult, DFT_COMPLEX_OUTPUT);

    vector<float> descriptor;
    for (int i = 0; i < 256; i++)
    {
        Vec2f v = fftResult.at<Vec2f>(i);
        float mag = sqrt(v[0] * v[0] + v[1] * v[1]);
        descriptor.push_back(mag);
    }

    // quitar componente DC
    descriptor.erase(descriptor.begin());

    // =====================================
    // MOMENTOS DE HU
    // =====================================

    Mat mask = Mat::zeros(binary.size(), CV_8UC1);

    drawContours(
        mask,
        contours,
        index,
        Scalar(255),
        FILLED);

    Moments Mhu = moments(mask);

    double hu[7];

    HuMoments(Mhu, hu);

    // convertir Hu a características

    for (int i = 0; i < 7; i++)
    {

        double value =
            -copysign(
                1.0,
                hu[i]) *
            log10(
                abs(hu[i]) + 1e-30);

        descriptor.push_back((float)value *0.2);
    }

    // normalización
    float norm = 0;

    for (float x : descriptor)
    {
        norm += x * x;
    }

    norm = sqrt(norm);

    for (float &x : descriptor)
    {
        x /= norm;
    }

    return descriptor;
}

int main()
{

    vector<Sample> train = loadDatabase("descriptores.csv");

    if (train.empty())
        return -1;

    cout << "Train cargado: " << train.size() << endl;

    vector<int> classes = {1, 3, 9, 11, 17, 19, 25};

    map<int, int> index;

    for (int i = 0; i < classes.size(); i++)
    {
        index[classes[i]] = i;
    }

    vector<vector<int>> matrix(7, vector<int>(7, 0));

    int total = 0;
    int correct = 0;

    vector<string> errors;

    // =============================
    // RECORRER TEST
    // =============================

    string base = "dataset_split/test";

    for (auto &folder : fs::directory_iterator(base))
    {
        string folderName = folder.path().filename().string();
        int realClass = stoi(folderName.substr(6));
        if (index.find(realClass) == index.end())
            continue;

        for (auto &file : fs::directory_iterator(folder))
        {
            string imgPath = file.path().string();
            vector<float> desc = processImage(imgPath);

            if (desc.empty())
                continue;

            float best = 999999;
            int predicted = -1;
            for (auto &sample : train)
            {
                float d = euclideanDistance(desc, sample.descriptor);
                if (d < best)
                {
                    best = d;
                    predicted = sample.label;
                }
            }

            int r = index[realClass];
            int c = index[predicted];

            matrix[r][c]++;
            total++;

            if (predicted == realClass)
            {
                correct++;
            }
            else
            {
                errors.push_back("Real: " + to_string(realClass) + " Predicha: " +
                                 to_string(predicted) + " Dist: " + to_string(best));
            }
        }
    }

    float acc = (float)correct / total * 100;

    cout << "\n============================\n";
    cout << "TEST TOTAL: " << total << endl;

    cout << "CORRECTAS: " << correct << endl;

    cout << "ACCURACY: " << fixed << setprecision(2) << acc << "%" << endl;

    cout << "============================\n";

    cout << "\nMATRIZ CONFUSION\n\n";

    cout << "R\\P ";

    for (int c : classes)
        cout << setw(5) << c;

    cout << endl;

    for (int i = 0; i < 7; i++)
    {
        cout << setw(3) << classes[i] << " ";

        for (int j = 0; j < 7; j++)
        {
            cout << setw(5)
                 << matrix[i][j];
        }

        cout << endl;
    }

    cout << "\nERRORES\n";

    for (auto &e : errors)
        cout << e << endl;

    return 0;
}