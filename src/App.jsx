import { useEffect, useRef, useState } from "react";
import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const handLandmarkerRef = useRef(null);
  const animationRef = useRef(null);
  const [isLoading, setIsLoading] = useState(true);
  const [handCount, setHandCount] = useState(0);

  useEffect(() => {
    initHandTracking();
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, []);

  const initHandTracking = async () => {
    // Step 1: Load MediaPipe AI model
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    );

    // Step 2: Create hand landmarker
    handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
    });

    // Step 3: Start camera
    await startCamera();
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
        audio: false,
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play();
          setIsLoading(false);
          detectHands();
        };
      }
    } catch (err) {
      console.error("Camera error:", err);
    }
  };

  const detectHands = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !handLandmarkerRef.current) return;

    const ctx = canvas.getContext("2d");
    const results = handLandmarkerRef.current.detectForVideo(
      video,
      performance.now()
    );

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (results.landmarks && results.landmarks.length > 0) {
      setHandCount(results.landmarks.length);

      results.landmarks.forEach((hand) => {
        drawHand(ctx, hand, canvas.width, canvas.height);
      });
    } else {
      setHandCount(0);
    }

    animationRef.current = requestAnimationFrame(detectHands);
  };

  const drawHand = (ctx, landmarks, width, height) => {
    // Draw connections between landmarks
    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8],       // Index
      [0, 9], [9, 10], [10, 11], [11, 12],  // Middle
      [0, 13], [13, 14], [14, 15], [15, 16],// Ring
      [0, 17], [17, 18], [18, 19], [19, 20],// Pinky
      [5, 9], [9, 13], [13, 17],            // Palm
    ];

    // Draw lines
    ctx.strokeStyle = "#00FF88";
    ctx.lineWidth = 2;
    connections.forEach(([a, b]) => {
      const pointA = landmarks[a];
      const pointB = landmarks[b];
      ctx.beginPath();
      ctx.moveTo(pointA.x * width, pointA.y * height);
      ctx.lineTo(pointB.x * width, pointB.y * height);
      ctx.stroke();
    });

    // Draw dots on each landmark
    landmarks.forEach((point, index) => {
      const x = point.x * width;
      const y = point.y * height;

      // Fingertips are bigger (4, 8, 12, 16, 20)
      const isFingertip = [4, 8, 12, 16, 20].includes(index);

      ctx.beginPath();
      ctx.arc(x, y, isFingertip ? 8 : 4, 0, Math.PI * 2);
      ctx.fillStyle = isFingertip ? "#FF3366" : "#00FF88";
      ctx.fill();
    });
  };

  return (
    <div style={{
      width: "100vw",
      height: "100vh",
      background: "black",
      display: "flex",
      justifyContent: "center",
      alignItems: "center",
      flexDirection: "column"
    }}>
      {isLoading && (
        <p style={{ color: "white", fontSize: "20px", position: "absolute" }}>
          Loading hand tracking AI...
        </p>
      )}

      {/* Hand counter */}
      <div style={{
        position: "absolute",
        top: 20,
        left: 20,
        color: "#00FF88",
        fontSize: "18px",
        zIndex: 10,
        fontFamily: "monospace"
      }}>
        Hands detected: {handCount}
      </div>

      <div style={{ position: "relative" }}>
        <video
          ref={videoRef}
          style={{
            width: "1280px",
            height: "720px",
            transform: "scaleX(-1)"
          }}
        />
        <canvas
          ref={canvasRef}
          width={1280}
          height={720}
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            transform: "scaleX(-1)"
          }}
        />
      </div>
    </div>
  );
}

export default App;