#include <utils.hpp>
int getMedianByHistogram(const cv::Mat& single_channel)
{
    // 히스토그램 계산 (256 bins)
    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange = { range };
    cv::Mat hist;
    cv::calcHist(&single_channel, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange);

    // 전체 화소 수의 절반
    double total = single_channel.total();
    double half = total / 2.0;

    // 누적합 돌면서 중간값 찾기
    double cumsum = 0;
    for (int i = 0; i < histSize; ++i) {
        cumsum += hist.at<float>(i);
        if (cumsum >= half) {
            return i;
        }
    }
    return 128; // 안전장치
}

void process(cv::Mat& dst_image, const cv::Mat& src_image)
{
    cv::Mat image_gray;
    double dp = 1;
    double minDist = 30;
    double canny = 60;
    double threshold = 25;
    int minRadius = 40;
    int maxRadius = 50;
    std::vector<cv::Vec3f> circles;
    int hue = 0;
    int lightness = 0;
    copy_image(dst_image, src_image);
    cv::cvtColor(src_image, image_gray, cv::COLOR_BGR2GRAY);
    cv::HoughCircles(image_gray, circles, cv::HOUGH_GRADIENT,
        dp, minDist, canny, threshold, minRadius, maxRadius);

    for( size_t i = 0; i < circles.size(); i++ )
    {
        cv::Vec3i c = circles[i];
        cv::Point center = cv::Point(c[0], c[1]);
        // circle outline
        int radius = c[2];
        cv::circle( dst_image, center, radius, cv::Scalar(0,255,0), 4);
        // circle center
        cv::circle( dst_image, center, 3, cv::Scalar(0,0,255), -1);
        cv::Mat roi = src_image(cv::Rect(cv::Point(c[0]-c[2], c[1]-c[2]), cv::Point(c[0]+c[2], c[1]+c[2]))).clone();
        cv::Mat roi_hls;
        cv::cvtColor(roi, roi_hls, cv::COLOR_BGR2HLS);
        std::vector<cv::Mat> channels;
        cv::split(roi_hls, channels);
        int median_l = getMedianByHistogram(channels[1]);
        if (median_l > lightness)
        {
            lightness = median_l;
            hue = getMedianByHistogram(channels[0]);
        }
    }
    bool is_recognized = false;
    std::string text;
    cv::Scalar color;
    if( (hue < 10) || (hue > 170))
    {
        is_recognized = true;
        text = "Red";
        color = cv::Scalar(0, 0, 255);
    }
    else if ((10 <= hue) && (hue < 30))
    {
        is_recognized = true;
        text = "Yellow";
        color = cv::Scalar(0, 165, 255);
    }
    else if ((30 <= hue) && (hue < 100))
    {
        is_recognized = true;
        text = "Green";
        color = cv::Scalar(0, 255, 0);
    }
    if (is_recognized)
    {
        cv::putText(dst_image, text, cv::Point(50, 50), 0, 1.0, color, 2);
    }
}

void copy_image(cv::Mat& dst_image, const cv::Mat& src_image)
{
    if (src_image.empty()) {
        cerr << "Error: Source image is empty!" << endl;
        return;
    }
    dst_image = src_image.clone();
}

