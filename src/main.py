import cv2
import logging
from models.faceRecognition import FaceRecognition
from models.database import Database

logger = logging.getLogger(__name__)
logging.basicConfig(filename="faceRecognition.log",
                    format='%(asctime)s %(message)s',
                    datefmt='%m/%d/%Y %I:%M:%S %p',
                    encoding='utf-8',
                    level=logging.DEBUG)

video_capture = cv2.VideoCapture(0)
fr = FaceRecognition(logger)

PROCESS_THIS_FRAME=True

print("Started")
while True:
    # Grab a single frame of video
    ret, frame = video_capture.read()
    frame=cv2.flip(frame, 1)
    # Only process every other frame of video to save time
    if PROCESS_THIS_FRAME and frame is not None :
        fr.process_frame(frame)

    PROCESS_THIS_FRAME = not PROCESS_THIS_FRAME

    # Display the resulting image
    #cv2.imshow('Video', frame)
    #if frame is not None and app.running:
    #    app.update(fr.show_frame(frame))

    # Hit 'q' on the keyboard to quit!
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam
video_capture.release()
#cv2.destroyAllWindows()
