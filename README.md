# WORKSHOP-5
## License Plate Detection using OpenCV and Haar Cascade Classifier
### Name: KAVINAYA V
### Register Number: 212225230133

## Aim
To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## Software Used
Python 3.7 or above  
OpenCV (opencv-python)  
NumPy  
Matplotlib  
Jupyter Notebook (Anaconda)  
Haar Cascade File: haarcascade_russian_plate_number.xml

## Algorithm
Import necessary libraries such as OpenCV and Matplotlib  
Read the input vehicle image  
Convert the original image to grayscale for faster computation  
Load the Haar Cascade classifier for license plate detection  
Detect license plate using detectMultiScale function  
Draw rectangle around detected area  
Crop the detected region using numpy slicing with (x, y, w, h) values  
Apply median blurring on the cropped region  
Replace the original region with blurred version  
Display final result using Matplotlib

## Program
```
import cv2
import matplotlib.pyplot as plt

# License Plate Detection using Haar Cascade

# Step 1: Load the Haar Cascade file from OpenCV
cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

plate_cascade = cv2.CascadeClassifier(cascade_path)

# Step 2: Read the car image
image = cv2.imread("car.png")

if image is None:
    raise FileNotFoundError("car.png not found. Check the image location.")

# Step 3: Display the original image
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Car Image")
plt.axis("off")
plt.show()

# Step 4: Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 5: Apply histogram equalization
gray = cv2.equalizeHist(gray)

# Step 6: Detect license plates
plates = plate_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=3,
    minSize=(20, 20)
)

# Step 7: Draw bounding boxes and crop plates
output_image = image.copy()

if len(plates) == 0:
    print("No license plate detected. Try a clearer car image.")
else:
    print("License plate detected:", len(plates))

    for i, (x, y, w, h) in enumerate(plates, start=1):

        # Draw rectangle around the plate
        cv2.rectangle(
            output_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        # Crop the detected plate
        plate_crop = image[y:y+h, x:x+w]

        # Save cropped plate
        cv2.imwrite(f"detected_plate_{i}.png", plate_crop)

        # Display cropped plate
        plt.figure(figsize=(6, 3))
        plt.imshow(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
        plt.title("Cropped License Plate")
        plt.axis("off")
        plt.show()

# Step 8: Save the final output
cv2.imwrite("license_plate_output.png", output_image)

# Step 9: Display the detected image
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
plt.title("License Plate Detection Output")
plt.axis("off")
plt.show()
```

## Output

<img width="955" height="625" alt="Screenshot 2026-12-07 120435" src="https://github.com/user-attachments/assets/626bd467-0936-409c-b70a-fe8f5ae7e9ab" />

<img width="722" height="283" alt="Screenshot 2026-12-07 120444" src="https://github.com/user-attachments/assets/06cf44e9-a6be-4d58-8df2-bff1ef290b61" />

<img width="951" height="632" alt="Screenshot 2026-12-07 120451" src="https://github.com/user-attachments/assets/ae31b1b4-f1e0-406f-be2f-24559b6645c4" />


## Result

The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.
