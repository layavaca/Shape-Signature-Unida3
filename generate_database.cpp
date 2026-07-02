#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <complex>
#include <filesystem>

using namespace cv;
using namespace std;

namespace fs = std::filesystem;

// =================================
// RESAMPLING
// =================================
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

// =================================
// PROCESAMIENTO COMPLETO
// =================================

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
    drawContours(mask,contours,index,Scalar(255),FILLED);
    Moments Mhu = moments(mask);

    double hu[7];
    HuMoments(Mhu, hu);

    // convertir Hu a características
    for (int i = 0; i < 7; i++)
    {
        double value = -copysign( 1.0, hu[i]) * log10( abs(hu[i]) + 1e-30);
        descriptor.push_back((float)value*0.2);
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
    vector<int> classes =
        {1, 3, 9, 11, 17, 19, 25};

    ofstream csv("descriptores.csv");

    csv << "imagen,clase";
    for (int i = 0; i < 262; i++)
        csv << ",d" << i;

    csv << "\n";
    string root = "dataset_augmented/train";

    for (int c : classes)
    {
        string folder = root + "/class_" + to_string(c);
        for (auto &file : fs::directory_iterator(folder))
        {
            string path = file.path().string();
            vector<float> desc = processImage(path);
            if (desc.empty())
                continue;

            csv << file.path().filename().string() << "," << c;

            for (float d : desc)
                csv << "," << d;

            csv << "\n";
            cout << "Procesada " << path << endl;
        }
    }

    csv.close();
    cout << "\nBASE GENERADA\n";
    return 0;
}