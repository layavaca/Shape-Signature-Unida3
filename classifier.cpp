#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <string>

using namespace std;
using namespace cv;

// ==============================
// ESTRUCTURA DEL DATASET
// ==============================

struct Sample
{
    int label;
    vector<float> descriptor;
};

// ==============================
// RESAMPLING CONTORNO
// ==============================

vector<Point2f> resampleContour(const vector<Point> &contour, int N)
{
    vector<Point2f> result;
    if (contour.empty())
        return result;

    double perimeter = arcLength(contour, true);
    double step = perimeter / N;
    double distance = 0;

    vector<Point2f> c2f( contour.begin(), contour.end());
    c2f.push_back(c2f[0]);
    result.push_back(c2f[0]);

    int i = 0;
    while (result.size() < N &&
           i < c2f.size() - 1)
    {
        double d =norm(c2f[i + 1] - c2f[i]);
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
    {
        result.push_back(c2f.back());
    }

    return result;
}

// ==============================
// DISTANCIA EUCLIDEA
// ==============================

float euclideanDistance( vector<float> &a, vector<float> &b)
{
    float sum = 0;
    for (int i = 0; i < a.size(); i++)
    {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sqrt(sum);
}

// ==============================
// CARGAR CSV
// ==============================

vector<Sample> loadDatabase(string file)
{
    vector<Sample> data;
    ifstream csv(file);
    if (!csv.is_open())
    {
        cout << "No se pudo abrir CSV" << endl;
        return data;
    }

    string line;
    getline(csv, line); // encabezado
    while (getline(csv, line))
    {
        stringstream ss(line);
        string item;
        getline(ss, item, ',');
        getline(ss, item, ',');
        Sample s;
        s.label = stoi(item);

        while (getline(ss, item, ','))
        {
            s.descriptor.push_back(
                stof(item));
        }
        data.push_back(s);
    }
    return data;
}

// ==============================
// GENERAR DESCRIPTOR DE IMAGEN
// ==============================

vector<float> processImage(string path)
{
    Mat img = imread(path);
    if (img.empty())
    {
        cout << "No se pudo abrir imagen: " << path << endl;
        return {};
    }
    resize( img, img, Size(500, 500), 0, 0, INTER_AREA);

    Mat gray;
    cvtColor( img, gray, COLOR_BGR2GRAY);

    Mat blurImg;
    GaussianBlur( gray, blurImg, Size(5, 5), 0);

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
    if (M.m00 == 0)
        return {};

    double xc = M.m10 / M.m00;
    double yc = M.m01 / M.m00;

    Mat complexInput( 256, 1, CV_32FC2);
    for (int i = 0; i < 256; i++)
    {
        complexInput.at<Vec2f>(i)[0] = points[i].x - xc;
        complexInput.at<Vec2f>(i)[1] = points[i].y - yc;
    }

    Mat fftResult;
    dft( complexInput, fftResult, DFT_COMPLEX_OUTPUT);
    vector<float> descriptor;
    for (int i = 0; i < 256; i++)
    {
        Vec2f v = fftResult.at<Vec2f>(i);
        float mag = sqrt( v[0] * v[0] + v[1] * v[1]);
        descriptor.push_back(mag);
    }

    // eliminar F0
    descriptor.erase( descriptor.begin());
    // normalizar F1
    float base = descriptor[0];
    if (base != 0)
    {
        for (float &x : descriptor) x /= base;
    }
    return descriptor;
}

// ==============================
// MAIN
// ==============================

int main()
{

    vector<Sample> database = loadDatabase( "descriptores.csv");

    cout << "Samples cargados: " << database.size() << endl;

    string testImage = "dataset_split/test/class_25/3266.jpg";

    vector<float> descriptor = processImage(testImage);

    if (descriptor.empty())
    {
        cout << "No se genero descriptor" << endl;
        return -1;
    }

    cout << "Descriptor generado: " << descriptor.size() << " valores" << endl;

    float best = 999999;
    int predicted = -1;
    for (auto &sample : database)
    {
        float d = euclideanDistance( descriptor, sample.descriptor);
        if (d < best)
        {
            best = d;
            predicted = sample.label;
        }
    }

    cout << "Prediccion: " << predicted << endl;
    cout << "Distancia: " << best << endl;

    return 0;
}