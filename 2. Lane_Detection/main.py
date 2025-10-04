import numpy as np
import cv2
from opencv_functions import *

def exp14(image_src, image_name): 
    h, w = image_src.shape[:2]
    ## SPLIT COLOR
    ### SPLIT YELLOW
    image_hls = cv2.cvtColor(image_src, cv2.COLOR_BGR2HLS)
    yellow_lower = np.array([10, 60, 130])
    yellow_upper = np.array([25, 180, 255])
    yellow_area = cv2.inRange(image_hls, yellow_lower, yellow_upper)
    ### SPLIT WHITE
    white_lower = np.array([0, 200, 128])
    white_upper = np.array([179, 255, 255])
    white_area = cv2.inRange(image_hls, white_lower, white_upper)
    ## SUM YELLOW + WHITE
    lane_area = yellow_area + white_area
    ## BEV TRANSFORM
    src = np.array([[w * 0.4, h * 0.65],
                   [w * 0.6, h * 0.65],
                   [w * 0.9, h * 0.9],
                   [w * 0.1, h * 0.9]], dtype=np.float32)
    dst = np.array([[w * 0.0, h * 0.0],
                   [w * 1.0, h * 0.0],
                   [w * 1.0, h * 1.0],
                   [w * 0.0, h * 1.0]], dtype=np.float32)
    image_bev = imagePerspectiveTransform(lane_area, src, dst)
    ## MORPH_CLOSE
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    image_bev_morph = cv2.morphologyEx(image_bev, cv2.MORPH_CLOSE, morph_kernel, iterations=1)
    ## CANNY EDGE
    image_bev_canny = cv2.Canny(image_bev_morph, 100, 200)
    ## FIND LINES
    lines = houghLinesP(image_bev_canny, rho=5, theta=5./180., threshold=100, minLineLength=100, maxLineGap=50)
    ## FILTER LINES
    def filter_lines(lines, deg_mean = 0, deg_diff_tol = 10):
        lines = np.array(lines)
        return_lines = []
        radians = np.arctan2(np.abs(lines[:,2] - lines[:, 0]), np.abs(lines[:,3] - lines[:, 1]))
        degrees = np.rad2deg(radians)
        for idx, degree in enumerate(degrees):
            if (deg_mean - deg_diff_tol) < degree < (deg_mean + deg_diff_tol):
                return_lines.append(lines[idx].tolist())
            elif (deg_mean + 180 - deg_diff_tol) < degree < (deg_mean + 180 + deg_diff_tol):
                return_lines.append(lines[idx].tolist())
            elif (deg_mean - 180 - deg_diff_tol) < degree < (deg_mean - 180 - deg_diff_tol):
                return_lines.append(lines[idx].tolist())
        return return_lines
    lines = filter_lines(lines, 0, 10)
    ## SPLIT LINES
    def split_lines(lines, image_width):
        center = int(image_width * 0.5)
        right_lines = []
        left_lines = []
        for line in lines:
            if line[0] < center and line[2] < center:
                left_lines.append(line)
            elif line[0] > center and line[2] > center:
                right_lines.append(line)
        return left_lines, right_lines
    left_lines, right_lines = split_lines(lines, w)
    ## SELECT_REPRESENT_LINE
    def get_one_line(lines, ymin, ymax, base_x):
        if len(lines) == 0:
            return []
        def compute_x(x0, y0, y, m):
            return (y - y0) / m + x0 if m != 0 else float('inf')
        lines_npy = np.array(lines)
        # 선분 길이 계산
        lengths = np.sqrt((lines_npy[:, 2] - lines_npy[:, 0])**2 + (lines_npy[:, 3] - lines_npy[:, 1])**2)
        # 길이에 따라 내림차순 정렬된 인덱스 추출
        sorted_indices = np.argsort(-lengths)
        # 정렬된 선분 배열
        sorted_lines = lines_npy[sorted_indices]
        x0 = (sorted_lines[0,0] + sorted_lines[0,2]) * 0.5
        y0 = (sorted_lines[0,1] + sorted_lines[0, 3]) * 0.5
        avg_slope = (((sorted_lines[0, 3] - sorted_lines[0, 1])) / ((sorted_lines[0, 2] - sorted_lines[0, 0] + 1e-5))) 
        xmin = compute_x(x0, y0, ymin, avg_slope)
        xmax = compute_x(x0, y0, ymax, avg_slope)
        return [(int(xmin), int(ymin)), (int(xmax), int(ymax))]
    left_line = get_one_line(left_lines, 0, h, 0)
    right_line = get_one_line(right_lines, 0, h, w)
    ## draw lines in BEV and compute steering angle
    steer_deg = 0
    black_image = makeBlackImage(h, w, True)
    if len(left_line) != 0:
        black_image = cv2.line(black_image, left_line[0], left_line[1], (0, 255, 0), 10) 
    if len(right_line) != 0:
        black_image = cv2.line(black_image, right_line[0], right_line[1], (0, 0, 255), 10)
    if len(left_line) != 0 and len(right_line) != 0:
        as_is_center = int((left_line[1][0] + right_line[1][0]) * 0.5)
        points = np.array([left_line[0],
                            right_line[0],
                            right_line[1],
                            left_line[1]], dtype=np.int32)
        black_image = cv2.fillPoly(black_image, [points.astype(np.int32)], (255, 0, 0))
        ## compute steering angle
        to_be_center = (left_line[0][0] + right_line[0][0]) * 0.5
        black_image = cv2.line(black_image, (as_is_center, 0), (as_is_center, h), (255, 255, 255), 5)
        black_image = cv2.rectangle(black_image, (as_is_center, 0), (int(to_be_center), 100), (0, 0, 255), -1)
        steer_deg = np.rad2deg(np.arctan2( to_be_center - as_is_center,h))
    image_drawed = imagePerspectiveTransform(black_image, dst, src)
    ## convert to original view
    non_zero_indices = image_drawed > 0
    image_dst = imageCopy(image_src)
    image_dst[non_zero_indices] = image_drawed[non_zero_indices]
    image_dst = cv2.putText(image_dst, f"Steer {steer_deg} degrees.", (10, 50), 0, 1.0, (0, 0, 0), 3)
    return image_dst