#!/usr/bin/env python3
"""
Simple People Detection for NVIDIA Jetson Nano (or any machine)
Detects and counts people in the frame.

Requirements:
    pip install ultralytics opencv-python numpy

Usage:
    python people_detector.py                    # Use webcam
    python people_detector.py --source video.mp4 # Use video file
    python people_detector.py --tensorrt         # Use TensorRT (Jetson)
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import argparse


class PeopleDetector:
    """Simple people detector using YOLOv8"""
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        use_tensorrt: bool = False
    ):
        print(f"Loading model: {model_path}...")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        
        # Optional TensorRT export for Jetson
        if use_tensorrt:
            print("Exporting to TensorRT (may take a few minutes first time)...")
            self.model.export(format='engine', device=0)
            engine_path = model_path.replace('.pt', '.engine')
            self.model = YOLO(engine_path)
        
        print("✓ Model loaded!")
    
    def detect(self, frame: np.ndarray) -> tuple:
        """
        Detect people in a frame.
        
        Returns:
            annotated_frame: Frame with bounding boxes drawn
            people: List of detected people with their info
        """
        # Run inference (only detect class 0 = person)
        results = self.model(
            frame, 
            verbose=False, 
            conf=self.confidence_threshold,
            classes=[0]  # Only detect people
        )
        
        people = []
        annotated = frame.copy()
        
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                # Store detection info
                people.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'center': ((x1 + x2) // 2, (y1 + y2) // 2)
                })
                
                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"Person {confidence:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(annotated, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Draw count
        count_text = f"People: {len(people)}"
        cv2.putText(annotated, count_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return annotated, people


def main():
    parser = argparse.ArgumentParser(description='Simple People Detection')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source: 0 for webcam, or path to video')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Detection confidence threshold (0-1)')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLO model path')
    parser.add_argument('--tensorrt', action='store_true',
                       help='Use TensorRT (recommended for Jetson)')
    parser.add_argument('--output', type=str, default=None,
                       help='Save output to video file')
    
    args = parser.parse_args()
    
    # Parse source
    source = int(args.source) if args.source.isdigit() else args.source
    
    # Initialize detector
    detector = PeopleDetector(
        model_path=args.model,
        confidence_threshold=args.confidence,
        use_tensorrt=args.tensorrt
    )
    
    # Open video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open {source}")
        return

    # Camera warmup: allow auto-exposure to adjust
    if isinstance(source, int):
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
    
    print(f"Video: {width}x{height} @ {fps:.1f} FPS")
    
    # Setup writer if saving
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Saving to: {args.output}")
    
    print("\nRunning detection... Press 'q' to quit")
    print("-" * 40)
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, str):
                    break
                continue
            
            # Detect people
            annotated, people = detector.detect(frame)
            frame_count += 1
            
            # Calculate FPS
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Add FPS to frame
            cv2.putText(annotated, f"FPS: {current_fps:.1f}", (10, height - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Print to console periodically
            if frame_count % 30 == 0:
                print(f"Frame {frame_count}: {len(people)} people detected | FPS: {current_fps:.1f}")
            
            # Save if recording
            if writer:
                writer.write(annotated)
            
            # Display
            cv2.imshow('People Detection', annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print("-" * 40)
        print(f"Processed {frame_count} frames")
        print(f"Average FPS: {current_fps:.1f}")


if __name__ == "__main__":
    main()
