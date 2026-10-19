import os
os.environ["QT_QPA_PLATFORM"] = 'xcb'
from ultralytics import YOLO
import cv2 as cv
import time
import gphoto2 as gp


model = YOLO("yolo11n_openvino_model")
cap = cv.VideoCapture(0)


if not cap.isOpened(): 
    print('no camera')
    exit()
last = -1
def bird_signal(frame):
    
    print('BIRD !!!!!', time.strftime('on %d %B %H %M %S'))
    camera = gp.Camera()
    try:
        camera.init()
    except gp.GPhoto2Error as e:
        return
    file_path = camera.capture(gp.GP_CAPTURE_IMAGE)
    print(f"Файл сохранен на камере: {file_path.folder}/{file_path.name}")
    camera_file = camera.file_get(
        file_path.folder, 
        file_path.name, 
        gp.GP_FILE_TYPE_NORMAL
    )
    
    camera_file.save(f'/home/nikin/Documents/code/ultimate-birder/frames/{time.strftime("%d-%m-%y%H-cd %M:%S")}BIRD.nef')
    del file_path
    del camera_file
    '''    target_path = os.path.join(os.getcwd(), file_path.name)
    camera_file = camera.file_get(
        file_path.folder, 
        file_path.name, 
        gp.GP_FILE_TYPE_NORMAL
    )
    camera_file.save(target_path)'''

    camera.exit()
    return

frame_timer = int(time.time())
frames_in_minute = 0
while True:
    ret, frame = cap.read()
    if not ret: 
        print('no frame')
        break
    cv.imshow('Live B1rd Monitor', frame)

    results = model(
        frame, 
        verbose=False, 
        conf=0.6, 
        classes=[14],
        device="intel:gpu")
    
    bird_in_frame = False
    for result in results:
        if len(result.boxes) > 0:
            bird_in_frame = True

    if  int(time.time()) - frame_timer >=60:
        frames_in_minute = 0
        frame_timer = int(time.time())

    if bird_in_frame and time.time() - last >= 5 and frames_in_minute <=5:
        bird_signal(frame)   
        last = time.time()
        frames_in_minute += 1

    if cv.waitKey(1) & 0xFF == ord('q'):
        break




cap.release()
cv.destroyAllWindows()