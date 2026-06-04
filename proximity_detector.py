#!/usr/bin/env python3
"""
Proximity Detection System for NVIDIA Jetson Nano
Detects when people get close to a specified object/pillar

Requirements:
    pip install ultralytics opencv-python numpy

For Jetson Nano optimized install:
    sudo apt-get update
    sudo apt-get install python3-pip libopenblas-base libopenmpi-dev
    pip3 install numpy opencv-python
    pip3 install ultralytics
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List
import argparse


@dataclass
class Detection:
    """Represents a detected object"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    center: Tuple[int, int]


class ProximityDetector:
    """
    Detects people near a reference object using YOLOv8.
    
    The reference object can be:
    - Automatically detected (e.g., a fire hydrant, bench, etc.)
    - Manually defined as a region of interest (ROI)
    """
    
    # COCO class names for reference
    COCO_CLASSES = {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
        5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
        10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
        56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
        62: 'tv', 63: 'laptop', 73: 'book', 74: 'clock', 75: 'vase'
    }
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",  # nano model for Jetson
        reference_class: Optional[str] = None,  # e.g., "fire hydrant", "bench"
        reference_roi: Optional[Tuple[int, int, int, int]] = None,  # manual ROI
        proximity_threshold_pixels: int = 150,
        confidence_threshold: float = 0.5,
        use_tensorrt: bool = False  # Enable for better Jetson performance
    ):
        """
        Initialize the proximity detector.
        
        Args:
            model_path: Path to YOLO model (will download if not exists)
            reference_class: COCO class name to use as reference object
            reference_roi: Manual region of interest (x1, y1, x2, y2)
            proximity_threshold_pixels: Distance in pixels to trigger alert
            confidence_threshold: Minimum detection confidence
            use_tensorrt: Export and use TensorRT engine (faster on Jetson)
        """
        self.reference_class = reference_class
        self.reference_roi = reference_roi
        self.proximity_threshold = proximity_threshold_pixels
        self.confidence_threshold = confidence_threshold
        
        print(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        
        # Optional: Export to TensorRT for better Jetson performance
        if use_tensorrt:
            print("Exporting to TensorRT (this may take a few minutes first time)...")
            self.model.export(format='engine', device=0)
            engine_path = model_path.replace('.pt', '.engine')
            self.model = YOLO(engine_path)
        
        print("Model loaded successfully!")
        
    def _get_center(self, bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        """Calculate center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    def _calculate_distance(self, point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def _bbox_distance(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """
        Calculate minimum distance between two bounding boxes.
        Returns 0 if boxes overlap.
        """
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Calculate gaps
        dx = max(0, max(x1_min - x2_max, x2_min - x1_max))
        dy = max(0, max(y1_min - y2_max, y2_min - y1_max))
        
        return np.sqrt(dx**2 + dy**2)
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """
        Process a single frame and detect proximity.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            annotated_frame: Frame with visualizations
            alerts: List of proximity alerts
        """
        # Run detection
        results = self.model(frame, verbose=False, conf=self.confidence_threshold)
        
        people = []
        reference_objects = []
        alerts = []
        
        # Parse detections
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = tuple(map(int, box.xyxy[0].tolist()))
                class_name = self.model.names[class_id]
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox,
                    center=self._get_center(bbox)
                )
                
                if class_name == 'person':
                    people.append(detection)
                elif self.reference_class and class_name == self.reference_class:
                    reference_objects.append(detection)
        
        # Use manual ROI if no reference class specified or none detected
        if self.reference_roi and not reference_objects:
            reference_center = self._get_center(self.reference_roi)
            reference_objects.append(Detection(
                class_id=-1,
                class_name="reference_point",
                confidence=1.0,
                bbox=self.reference_roi,
                center=reference_center
            ))
        
        # Check proximity
        for person in people:
            for ref_obj in reference_objects:
                distance = self._bbox_distance(person.bbox, ref_obj.bbox)
                
                is_close = distance < self.proximity_threshold
                
                if is_close:
                    alerts.append({
                        'person_center': person.center,
                        'reference_center': ref_obj.center,
                        'distance': distance,
                        'reference_class': ref_obj.class_name
                    })
        
        # Draw visualizations
        annotated_frame = self._draw_annotations(frame, people, reference_objects, alerts)
        
        return annotated_frame, alerts
    
    def _draw_annotations(
        self, 
        frame: np.ndarray, 
        people: List[Detection],
        reference_objects: List[Detection],
        alerts: List[dict]
    ) -> np.ndarray:
        """Draw bounding boxes and proximity indicators"""
        annotated = frame.copy()
        
        # Draw reference objects/ROI (blue)
        for ref in reference_objects:
            x1, y1, x2, y2 = ref.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            label = f"Reference: {ref.class_name}"
            cv2.putText(annotated, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Draw people
        for person in people:
            x1, y1, x2, y2 = person.bbox
            
            # Check if this person triggered an alert
            is_alert = any(
                alert['person_center'] == person.center 
                for alert in alerts
            )
            
            # Red if close, green if safe
            color = (0, 0, 255) if is_alert else (0, 255, 0)
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"Person {person.confidence:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw proximity lines for alerts
        for alert in alerts:
            cv2.line(annotated, 
                    alert['person_center'], 
                    alert['reference_center'],
                    (0, 0, 255), 2)
            
            # Show distance
            mid_point = (
                (alert['person_center'][0] + alert['reference_center'][0]) // 2,
                (alert['person_center'][1] + alert['reference_center'][1]) // 2
            )
            cv2.putText(annotated, f"{alert['distance']:.0f}px",
                       mid_point, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw alert banner if needed
        if alerts:
            cv2.rectangle(annotated, (0, 0), (frame.shape[1], 40), (0, 0, 255), -1)
            cv2.putText(annotated, f"⚠ PROXIMITY ALERT: {len(alerts)} person(s) too close!",
                       (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated


def select_roi(video_source):
    """Interactive ROI selection from first frame"""
    cap = cv2.VideoCapture(video_source)

    # Camera warmup: allow auto-exposure to adjust
    if isinstance(video_source, int):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 150)
        time.sleep(1.0)
        for _ in range(5):
            cap.read()

    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError("Could not read from video source")
    
    print("Select the reference object/pillar region and press ENTER or SPACE")
    print("Press 'c' to cancel selection")
    
    roi = cv2.selectROI("Select Reference Object", frame, fromCenter=False)
    cv2.destroyAllWindows()
    
    if roi == (0, 0, 0, 0):
        return None
    
    # Convert from (x, y, w, h) to (x1, y1, x2, y2)
    x, y, w, h = roi
    return (x, y, x + w, y + h)


def main():
    parser = argparse.ArgumentParser(description='Proximity Detection for Jetson Nano')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source: 0 for webcam, or path to video file')
    parser.add_argument('--reference-class', type=str, default=None,
                       help='COCO class name for reference object (e.g., "fire hydrant", "bench")')
    parser.add_argument('--select-roi', action='store_true',
                       help='Manually select reference region')
    parser.add_argument('--threshold', type=int, default=150,
                       help='Proximity threshold in pixels')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Detection confidence threshold')
    parser.add_argument('--tensorrt', action='store_true',
                       help='Use TensorRT optimization (recommended for Jetson)')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLO model path')
    parser.add_argument('--output', type=str, default=None,
                       help='Output video path (optional)')
    
    args = parser.parse_args()
    
    # Parse video source
    video_source = int(args.source) if args.source.isdigit() else args.source
    
    # Select ROI if requested
    reference_roi = None
    if args.select_roi:
        reference_roi = select_roi(video_source)
        if reference_roi:
            print(f"Selected ROI: {reference_roi}")
    
    # Initialize detector
    detector = ProximityDetector(
        model_path=args.model,
        reference_class=args.reference_class,
        reference_roi=reference_roi,
        proximity_threshold_pixels=args.threshold,
        confidence_threshold=args.confidence,
        use_tensorrt=args.tensorrt
    )
    
    # Open video source
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Could not open video source: {video_source}")
        return

    # Camera warmup: allow auto-exposure to adjust
    if isinstance(video_source, int):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # Enable auto-exposure
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 150)   # Increase brightness
        print("Warming up camera...")
        time.sleep(1.0)  # Give camera time to adjust
        # Discard a few frames to let auto-exposure settle
        for _ in range(5):
            cap.read()
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer if output specified
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
    
    print("\nStarting proximity detection...")
    print("Press 'q' to quit, 'r' to reselect ROI, 's' to save screenshot")
    print("-" * 50)
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(video_source, str):
                    break  # End of video file
                continue  # Camera hiccup, try again
            
            # Process frame
            annotated_frame, alerts = detector.process_frame(frame)
            
            # Calculate and display FPS
            frame_count += 1
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            
            cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", 
                       (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 0), 2)
            
            # Print alerts to console
            if alerts:
                print(f"[ALERT] {len(alerts)} person(s) within {args.threshold}px of reference!")
            
            # Write to output if specified
            if writer:
                writer.write(annotated_frame)
            
            # Display
            cv2.imshow('Proximity Detection', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Reselect ROI
                cv2.destroyAllWindows()
                new_roi = select_roi(video_source)
                if new_roi:
                    detector.reference_roi = new_roi
                    print(f"New ROI selected: {new_roi}")
            elif key == ord('s'):
                # Save screenshot
                screenshot_path = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(screenshot_path, annotated_frame)
                print(f"Screenshot saved: {screenshot_path}")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print("-" * 50)
        print(f"Processed {frame_count} frames in {elapsed:.1f}s")
        print(f"Average FPS: {current_fps:.1f}")


if __name__ == "__main__":
    main()
