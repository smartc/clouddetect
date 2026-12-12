"""Building and evaluating new models from captured frames.

The pipeline, each step a ``python -m clouddetect`` command::

    ha-stats        fetch hourly Home Assistant statistics (optional label source)
    autolabel       label captured frames Clear / Cloudy / Hold from independent sensors
    contact-sheet   spot-check a sample of the labels
    build-dataset   gather labelled frames into an ImageFolder set (clear/, cloudy/)
    train           fine-tune MobileNetV3-Small, export ONNX straight into models/
    evaluate        compare models on held-out days or hand-labelled folders

``autolabel``, ``build-dataset`` and ``contact-sheet`` need only the service's
own requirements.  ``train`` and ``evaluate`` need requirements-training.txt.
"""
