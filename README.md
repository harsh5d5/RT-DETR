# RT-DETR Object Detection and Tracking

basically the code is object detection, multi object tracking using rt-detr model and also include the bytetrack and opencv


## Architecture    

![RT-DETR Architecture](image%201.png)

## What it does

- detects objects like person, car, motorcycle from video using RT-DETR model
- tracks each object across frames using bytetrack so each object gets a unique ID
- draws bounding boxes with class name and confidence on each frame
- shows FPS on screen and saves the output video

## Output

![Output](output.gif)

## How to run

```bash
pip install opencv-python numpy ultralytics
```

put your video as `test.mp4` in the folder and run:

```bash
python test_3.py
```

press `q` to stop. output saves to `output_video.mp4`

## Built with

- RT-DETR (rtdetr-l.pt) for detection
- ByteTrack for tracking
- OpenCV for video processing and drawing
- Ultralytics framework
