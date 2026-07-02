#include <opencv2/opencv.hpp>
#include <iostream>
#include <complex>
#include <vector>
#include <cmath>
#include <fstream>

using namespace cv;
using namespace std;

// =====================================
// RE-MUESTREO DE CONTORNO (INTERPOLADO)
// =====================================
vector<Point2f> resampleContour(const vector<Point> &contour, int N)
{
    vector<Point2f> result;
    if (contour.empty())
        return result;

    double perimeter = arcLength(contour, true);
    double step = perimeter / N;
    double distance = 0;

    // Convertimos a Point2f para mayor precisión en la interpolación
    vector<Point2f> c2f(contour.begin(), contour.end());
    c2f.push_back(contour[0]); // Cerrar el contorno

    result.push_back(c2f[0]);
    int i = 0;

    while (result.size() < N && i < c2f.size() - 1)
    {
        double d = norm(c2f[i + 1] - c2f[i]);
        if (distance + d >= step)
        {
            // Interpolar el punto exacto
            double t = (step - distance) / d;
            Point2f pt = c2f[i] + t * (c2f[i + 1] - c2f[i]);
            result.push_back(pt);

            // El nuevo punto de partida ficticio es el punto interpolado
            c2f[i] = pt;
            distance = 0;
        }
        else
        {
            distance += d;
            i++;
        }
    }

    // Asegurar que siempre devuelva exactamente N puntos
    while (result.size() < N)
    {
        result.push_back(c2f.back());
    }

    return result;
}

int main()
{
    string path = "dataset_split/train/class_25/3230.jpg";
    Mat img = imread(path);

    if (img.empty())
    {
        cout << "No se pudo abrir la imagen: " << path << endl;
        return -1;
    }

    // REDUCCION
    resize(img, img, Size(500, 500), 0, 0, INTER_AREA);

    // GRAY
    Mat gray;
    cvtColor(img, gray, COLOR_BGR2GRAY);

    // BLUR
    Mat blurImg;
    GaussianBlur(gray, blurImg, Size(5, 5), 0);

    // THRESHOLD
    Mat binary;
    adaptiveThreshold(blurImg, binary, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 21, 5);

    // CONTORNOS
    vector<vector<Point>> contours;
    findContours(binary, contours, RETR_EXTERNAL, CHAIN_APPROX_NONE);

    cout << "Contornos encontrados: " << contours.size() << endl;

    if (contours.empty())
    {
        cout << "No se encontraron contornos." << endl;
        return -1;
    }

    // BUSCAR MAYOR CONTORNO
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

    cout << "Area mayor contorno: " << maxArea << endl;

    vector<Point> contour = contours[index];
    cout << "Puntos originales: " << contour.size() << endl;

    // ============================
    // RESAMPLING
    // ============================
    int N = 256;
    vector<Point2f> sampled = resampleContour(contour, N);
    cout << "Puntos despues de resampling: " << sampled.size() << endl;

    // ============================
    // CENTROIDE
    // ============================
    Moments M = moments(sampled);
    if (M.m00 == 0)
        M.m00 = 0.0001; // Evitar división por cero
    double xc = M.m10 / M.m00;
    double yc = M.m01 / M.m00;

    cout << "Centroide: " << xc << " , " << yc << endl;

    // ============================
    // SHAPE SIGNATURE & PREPARACIÓN DFT
    // ============================
    // Creamos la matriz compleja directamente (1 fila/columna con 2 canales)
    Mat complexInput(N, 1, CV_32FC2);

    for (int i = 0; i < N; i++)
    {
        float real = sampled[i].x - xc;
        float imag = sampled[i].y - yc;

        complexInput.at<Vec2f>(i)[0] = real;
        complexInput.at<Vec2f>(i)[1] = imag;
    }

    // ============================
    // CALCULAR DFT (Faltaba en tu código)
    // ============================
    Mat fftResult;
    dft(complexInput, fftResult, DFT_COMPLEX_OUTPUT);

    // ============================
    // DESCRIPTORES DE MAGNITUD
    // ============================
    vector<float> descriptor;
    for (int i = 0; i < fftResult.rows; i++)
    {
        Vec2f value = fftResult.at<Vec2f>(i);
        float magnitude = sqrt(value[0] * value[0] + value[1] * value[1]);
        descriptor.push_back(magnitude);
    }
    cout << "Descriptores de Fourier calculados: " << descriptor.size() << endl;

    // ============================
    // NORMALIZACION POR PRIMER ARMÓNICO
    // ============================

    float base = descriptor[1];
    if (base == 0)
        base = 0.0001f;
    for (int i = 0; i < descriptor.size(); i++)
    {
        descriptor[i] /= base;
    }

    descriptor.erase(descriptor.begin());
    cout << "Primeros 10 valores normalizados (sin componente DC):" << endl;

    for (int i = 0; i < 10 && i < descriptor.size(); i++)
    {
        cout << descriptor[i] << endl;
    }

    cout << "Descriptor normalizado. Elementos restantes: " << descriptor.size() << endl;

    // ============================
    // GUARDAR EN ARCHIVO
    // ============================
    ofstream out("descriptor.txt");
    if (out.is_open())
    {
        for (size_t i = 0; i < descriptor.size(); i++)
        {
            out << descriptor[i];
            if (i < descriptor.size() - 1)
                out << ","; // Evita la coma al final
        }
        out.close();
        cout << "Descriptor guardado de manera exitosa en descriptor.txt" << endl;
    }
    else
    {
        cout << "Error al abrir el archivo para escribir." << endl;
    }

    // ============================
    // VISUALIZACIÓN
    // ============================
    Mat result = img.clone();

    for (const auto &p : sampled)
    {
        circle(result, p, 2, Scalar(255, 0, 0), -1);
    }
    circle(result, Point(xc, yc), 5, Scalar(0, 255, 0), -1);

    imshow("Original", img);
    imshow("Binary", binary);
    imshow("Contorno 256 puntos", result);

    waitKey(0);
    return 0;
}