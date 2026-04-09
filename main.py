import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def get_image_paths_from_folder(folder_path):
    supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp')

    if not os.path.exists(folder_path):
        raise ValueError(f"Папка не знайдена: {folder_path}")

    files = os.listdir(folder_path)

    image_files = [
        f for f in files
        if f.lower().endswith(supported_extensions)
    ]

    if not image_files:
        raise ValueError("У вказаній папці не знайдено зображень.")

    image_files.sort()

    full_paths = [os.path.join(folder_path, f) for f in image_files]
    return full_paths


def load_images(paths):
    images = []
    valid_paths = []

    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Не вдалося завантажити: {path}")
            continue
        images.append(img)
        valid_paths.append(path)

    if len(images) < 2:
        raise ValueError("Потрібно щонайменше 2 коректних зображення для побудови панорами.")

    return images, valid_paths


def detect_and_describe(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(3000)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_features(desc1, desc2):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc1, desc2)
    matches = sorted(matches, key=lambda x: x.distance)
    return matches


def find_homography_ransac(kp1, kp2, matches):
    if len(matches) < 4:
        return None, None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return H, mask


def warp_and_stitch(img1, img2, H):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners_img1 = np.float32([
        [0, 0],
        [0, h1],
        [w1, h1],
        [w1, 0]
    ]).reshape(-1, 1, 2)

    corners_img2 = np.float32([
        [0, 0],
        [0, h2],
        [w2, h2],
        [w2, 0]
    ]).reshape(-1, 1, 2)

    transformed_corners_img1 = cv2.perspectiveTransform(corners_img1, H)
    all_corners = np.concatenate((transformed_corners_img1, corners_img2), axis=0)

    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    translation = [-xmin, -ymin]

    T = np.array([
        [1, 0, translation[0]],
        [0, 1, translation[1]],
        [0, 0, 1]
    ])

    result = cv2.warpPerspective(img1, T @ H, (xmax - xmin, ymax - ymin))
    result[translation[1]:h2 + translation[1], translation[0]:w2 + translation[0]] = img2

    return result


def crop_black_borders(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)
    return image[y:y + h, x:x + w]


def stitch_two_images(img1, img2):
    kp1, desc1 = detect_and_describe(img1)
    kp2, desc2 = detect_and_describe(img2)

    if desc1 is None or desc2 is None:
        raise ValueError("Не вдалося знайти дескриптори на одному із зображень.")

    matches = match_features(desc1, desc2)

    if len(matches) < 4:
        raise ValueError("Недостатньо збігів для побудови гомографії.")

    H, mask = find_homography_ransac(kp1, kp2, matches)

    if H is None:
        raise ValueError("Не вдалося обчислити гомографію.")

    result = warp_and_stitch(img1, img2, H)
    result = crop_black_borders(result)

    return result, len(kp1), len(kp2), len(matches)


def stitch_multiple_images(images):
    panorama = images[0]

    for i in range(1, len(images)):
        print(f"\nСклеювання зображення {i} з {i + 1}...")
        panorama, kp1_count, kp2_count, matches_count = stitch_two_images(panorama, images[i])
        print(f"Ключових точок на першому зображенні: {kp1_count}")
        print(f"Ключових точок на другому зображенні: {kp2_count}")
        print(f"Кількість збігів: {matches_count}")

    return panorama


def show_image(title, image):
    plt.figure(figsize=(14, 8))
    plt.title(title)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()


def main():
    # Вкажи тут папку із зображеннями
    folder_path = r"C:\images"

    image_paths = get_image_paths_from_folder(folder_path)

    print("Знайдені зображення:")
    for path in image_paths:
        print(path)

    images, valid_paths = load_images(image_paths)

    print(f"\nУспішно завантажено {len(images)} зображень.")

    # Якщо зображень дуже багато, можна взяти тільки перші кілька
    max_images = 10
    images = images[:max_images]
    valid_paths = valid_paths[:max_images]

    print(f"Для панорами буде використано {len(images)} зображень:")
    for path in valid_paths:
        print(path)

    panorama = stitch_multiple_images(images)

    show_image("Готова панорама", panorama)

    output_path = os.path.join(folder_path, "panorama_result.jpg")
    cv2.imwrite(output_path, panorama)
    print(f"\nПанораму збережено у файл: {output_path}")


if __name__ == "__main__":
    main()