#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// ==========================
// ROTACION
// ==========================

Mat rotateImage(Mat img, double angle)
{
    Point2f center(img.cols / 2.0, img.rows / 2.0);
    Mat M = getRotationMatrix2D(center,angle,1.0);
    Mat result;
    warpAffine(img,result,M,img.size(),INTER_LINEAR,BORDER_CONSTANT,Scalar(255));

    return result;
}

// ==========================
// ESCALA
// ==========================

Mat scaleImage(Mat img, double factor)
{
    Mat resized;
    resize(img,resized,Size(),factor,factor,INTER_LINEAR);
    Mat result(img.size(),img.type(),Scalar(255));

    int x =(result.cols - resized.cols) / 2;

    int y =(result.rows - resized.rows) / 2;

    if (x >= 0 && y >= 0 &&
        x + resized.cols < result.cols &&
        y + resized.rows < result.rows)
    {
        resized.copyTo(
            result(Rect(x,y,resized.cols,resized.rows)));
    }
    else
    {
        resize(resized,result,img.size());
    }
    return result;
}

// ==========================
// MAIN
// ==========================

int main()
{
    string input ="dataset_split/train";
    string output ="dataset_augmented/train";

    vector<int> classes ={1, 3, 9, 11, 17, 19, 25};

    fs::create_directories(output);
    for (int c : classes)
    {
        string inFolder =input + "/class_" + to_string(c);
        string outFolder =output + "/class_" + to_string(c);

        fs::create_directories(outFolder);
        for (auto &file :fs::directory_iterator(inFolder))
        {
            Mat img =imread(file.path().string());
            if (img.empty())
                continue;

            string name =file.path().stem().string();
            string ext = ".jpg";

            // original
            imwrite(outFolder + "/" + name + "_0" + ext,img);

            // rotacion -15
            imwrite(outFolder + "/" + name + "_r-15" + ext,rotateImage(img, -15));

            // rotacion +15
            imwrite(outFolder + "/" + name + "_r15" + ext,rotateImage(img, 15));

            // escala 90%
            imwrite(outFolder + "/" + name + "_s90" + ext,scaleImage(img, 0.9));

            // escala 110%

            imwrite(outFolder + "/" + name + "_s110" + ext,scaleImage(img, 1.1));
        }
        cout << "Clase " << c << " terminada" << endl;
    }

    cout << "\nDATA AUGMENTATION FINALIZADO\n";
    return 0;
}