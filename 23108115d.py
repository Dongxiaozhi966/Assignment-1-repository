#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage
from ultralytics import YOLO

class VehicleDetectionPipeline:
    def __init__(self):
        rospy.init_node('yolo_vehicle_detector', anonymous=True)
        self.image_topic = rospy.get_param("~image_topic", "/hikcamera/image_2/compressed")
        self.model = YOLO("yolov8n.pt")
        self.target_classes = [2, 3, 5, 7]
        self.conf_threshold = rospy.get_param("~conf_threshold", 0.25)

        self.image_sub = rospy.Subscriber(
            self.image_topic, CompressedImage, self.image_callback,
            queue_size=1, buff_size=2**24
        )

        self.frame_count = 0
        self.total_detections = 0
        self.video_writer = None
        self.window_name = "Vehicle Detection Output"
        rospy.loginfo("Vehicle detection node started successfully!")

    def image_callback(self, msg):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                rospy.logwarn("Empty frame received, skipping.")
                return
        except Exception as e:
            rospy.logerr(f"Image decode error: {str(e)}")
            return

        if self.video_writer is None:
            h, w = frame.shape[:2]
            self.video_writer = cv2.VideoWriter(
                "results/detection_output.mp4",
                cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h)
            )

        results = self.model(frame, classes=self.target_classes, conf=self.conf_threshold, verbose=False)
        current_detections = 0
        annotated_frame = frame.copy()

        for res in results:
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_name = self.model.names[int(box.cls[0])]
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"{cls_name} {conf:.2f}",
                            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                current_detections += 1

        self.frame_count += 1
        self.total_detections += current_detections
        cv2.putText(annotated_frame,
                    f"Frame: {self.frame_count} | Current: {current_detections} | Total: {self.total_detections}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow(self.window_name, annotated_frame)
        cv2.waitKey(1)
        self.video_writer.write(annotated_frame)
        rospy.loginfo(f"Frame {self.frame_count}: {current_detections} vehicles detected")

    def spin(self):
        try:
            rospy.spin()
        finally:
            cv2.destroyAllWindows()
            if self.video_writer is not None:
                self.video_writer.release()
                rospy.loginfo("Annotated video saved to results/detection_output.mp4")
            rospy.loginfo("Vehicle detection node shutdown.")

if __name__ == '__main__':
    try:
        pipeline = VehicleDetectionPipeline()
        pipeline.spin()
    except Exception as e:
        rospy.logerr(f"Node startup failed: {str(e)}")
        cv2.destroyAllWindows()