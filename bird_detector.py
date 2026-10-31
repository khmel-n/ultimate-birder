import os
os.environ["QT_QPA_PLATFORM"] = 'xcb'
from ultralytics import YOLO
import cv2 as cv
import time
import gphoto2 as gp
import concurrent.futures as ccf

def bird_signal(frame):
    
    print('Bird !!!!!', time.strftime('on %d %B %H %M %S'))


    camera = gp.Camera()
    try:
        camera.init()
    except gp.GPhoto2Error as e:
        print('No Camera')
        time.sleep(5)
        print(" let's imagine that photo was taken")
        return 1
    
    try:
        file_path = camera.capture(gp.GP_CAPTURE_IMAGE)
    except gp.GPhoto2Error as e:
        print('No Camera')
        time.sleep(5)
        print(" let's imagine that photo was taken")
        return 1
    
    camera_file = camera.file_get(
        file_path.folder, 
        file_path.name, 
        gp.GP_FILE_TYPE_NORMAL
    )
    
    camera_file.save(f'/home/nikin/Documents/code/ultimate-birder/frames/{time.strftime("%d-%m-%y%H-cd %M:%S")}Dog.nef')
    del file_path
    del camera_file

    camera.exit()

    return 0 

if __name__ == '__main__':

    threads = []
    executor = ccf.ThreadPoolExecutor(max_workers=8)
    model = YOLO("yolo11n_openvino_model")

    cap = cv.VideoCapture(0)
    #cap = cv.VideoCapture('http://192.168.0.79:8080/video')

    if not cap.isOpened(): 
        print('no camera')
        exit()
    last = -1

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
            conf=0.4, 
            classes=[14],
            device="intel:gpu",
            show = False)
        
        bird_in_frame = False
        for result in results:
            if len(result.boxes) > 0:
                bird_in_frame = True

        if  int(time.time()) - frame_timer >=60:
            frames_in_minute = 0
            frame_timer = int(time.time())

        if bird_in_frame and time.time() - last >= 5 and frames_in_minute <=5:
            future = executor.submit(bird_signal, frame)
            threads.append(future)
            last = time.time()
            frames_in_minute += 1

        for z in threads:
            if z.done():
                if z.result() != 0:
                    print('Error was encountered while taking the photo')
                    threads.remove(z)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    executor.shutdown(wait=False)
    cap.release()
    cv.destroyAllWindows()