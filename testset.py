ANSWERABLE = [
    {"q": "How much RAM did response.content use when downloading a 200 MB file?",
     "ref": "432 MB", "source": "python-download-file.mdx",
     "evidence": ["432 MB"]},
    {"q": "How many camera photos did the simple resize loop save sideways or mirrored?",
     "ref": "10", "source": "batch-resize-images-python.mdx",
     "evidence": ["10 camera photos", "All 10 test photos"]},
    # ... 28 more
]
UNANSWERABLE = [
    "How do I send an SMS with Twilio from Python?",
    "What is the default port of the RabbitMQ management UI?",
    # ... 6 more
]
