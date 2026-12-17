#!/usr/bin/env python3
"""
Bee Annotator - Video Instance Segmentation with Human-in-the-Loop Training
Main application entry point
"""

import os
import sys
import argparse

# Set PyTorch CUDA memory allocator config BEFORE any CUDA/PyTorch imports
# This prevents memory fragmentation during training
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
# An Apple GPU lacks a few operations; let those run on the CPU instead of failing.
# Like the setting above, this must be in place before PyTorch is imported.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from core.gpu import limit_apple_gpu_memory

limit_apple_gpu_memory()  # also before PyTorch is imported

# Background threads (saving, uploading assigned work, sidebar summaries) share Python's interpreter
# lock with the window. By default a busy thread keeps it for 5 ms at a time, and handling one mouse
# move takes it several times. With an upload running, drawing went from 1 ms a mouse move to as much
# as 79 ms; at 0.5 ms the worst was 20 ms (measured 2026-12-17 on a 4056 x 3040 frame).
sys.setswitchinterval(0.0005)

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon

from gui.main_window import MainWindow
from gui.project_sync_dialog import choose_contributor
from gui.shared_profiles import stop_profile_sync
from gui.lab_startup import ensure_computer_setup, check_session_connection


def parse_args():
    parser = argparse.ArgumentParser(description='Bee Annotator - Video Instance Segmentation Tool')
    parser.add_argument('--video', type=str, help='Path to video file to load on startup')
    parser.add_argument('--project', type=str, help='Path to project directory to load on startup')
    parser.add_argument('--sam2-checkpoint', type=str, help='Path to SAM2 checkpoint (.pt) to load on startup')
    parser.add_argument('--coarse-yolo-checkpoint', type=str, help='Path to coarse-grained YOLO checkpoint (.pt) to load on startup')
    parser.add_argument('--bbox-checkpoint', type=str, help='Path to YOLO BBox detection checkpoint (.pt) to load on startup')
    parser.add_argument('--instance-focused-checkpoint', type=str, help='Path to instance-focused YOLO checkpoint (.pt) to load on startup')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    app.setApplicationName("Bee Annotator")
    app.setOrganizationName("BeeWhere")
    app.setDesktopFileName("org.beewhere.Annotator")
    app.setWindowIcon(QIcon.fromTheme("applications-graphics"))

    try:
        if not ensure_computer_setup():
            return
        session = choose_contributor()
        if session is None:
            return
        check_session_connection(session['name'])
        # Create main window with optional checkpoints
        window = MainWindow(
            sam2_checkpoint=args.sam2_checkpoint,
            coarse_yolo_checkpoint=args.coarse_yolo_checkpoint,
            bbox_checkpoint=args.bbox_checkpoint,
            instance_focused_checkpoint=args.instance_focused_checkpoint
        )
        window.set_contributor(session)

        # Load project if specified
        if args.project:
            window.load_project(args.project)
        elif not args.video and window.workflow.home.auto_resume.isChecked():
            window.workflow.resume()

        # A command-line video still goes through the existing import workflow.
        if args.video:
            window.load_video(args.video)

        window.show()
        sys.exit(app.exec())
    finally:
        # Startup may fail before QApplication.exec(), when aboutToQuit cannot run.
        stop_profile_sync()


if __name__ == '__main__':
    main()
