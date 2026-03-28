import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import {
  Chart as ChartJS,
  ArcElement,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import { Pie, Line } from 'react-chartjs-2';
import { Send, Mic, Activity, Search } from 'lucide-react';

ChartJS.register(
  ArcElement,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

const API_BASE = 'http://localhost:8000';

const emotionColors = {
  joy: '#ffdd00',
  sadness: '#4facfe',
  anger: '#ff0844',
  fear: '#667eea',
  surprise: '#fda085',
  neutral: '#94a3b8',
  disgust: '#a8c0ff'
};

function App() {
  const [messages, setMessages] = useState([]);
  const [inputVal, setInputVal] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  
  const chatEndRef = useRef(null);

  // Initialize Speech Recognition
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const recognition = SpeechRecognition ? new SpeechRecognition() : null;

  useEffect(() => {
    // Add an initial greeting from the bot
    setMessages([{
      id: 1,
      sender: 'bot',
      text: 'Hello! I am your Advanced Emotion AI. Type a message or use your microphone, and I will analyze the emotional intent and intensity behind your words using deep learning context embeddings!',
      emotions: [],
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    }]);
  }, []);

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSend = async (textOverride = null) => {
    const textToSend = textOverride || inputVal;
    if (!textToSend.trim()) return;

    if (!textOverride) setInputVal('');

    const newUserMsg = {
      id: Date.now(),
      sender: 'user',
      text: textToSend,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };
    
    setMessages(prev => [...prev, newUserMsg]);
    setIsLoading(true);

    try {
      // Parallel API Calls (Predict + Explain)
      const [predRes, explainRes] = await Promise.all([
        axios.post(`${API_BASE}/predict`, { text: textToSend }),
        axios.post(`${API_BASE}/explain`, { text: textToSend })
      ]);

      const data = predRes.data;
      const explanation = explainRes.data.important_words || {};

      const primaryEmotion = data.primary_emotion;
      const intensity = data.intensity;
      const labels = data.emotions.map(e => String(e).charAt(0).toUpperCase() + String(e).slice(1));

      // Construct bot reply based on emotion
      let botReply = `I detect `;
      if (labels.length > 1) {
        botReply += `a mix of ${labels.join(' and ')}`;
      } else {
        botReply += `${labels[0]}`;
      }
      botReply += ` with ${intensity} intensity.`;
      
      const newBotMsg = {
        id: Date.now() + 1,
        sender: 'bot',
        text: botReply,
        raw_emotion: primaryEmotion,
        emotions: labels,
        intensity: intensity,
        confidences: data.confidences,
        explanation: explanation,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      };

      setMessages(prev => [...prev, newBotMsg]);

    } catch (err) {
      console.error(err);
      setMessages(prev => [...prev, {
        id: Date.now() + 1,
        sender: 'bot',
        text: "Sorry, I couldn't process that. Make sure the backend API is running on port 8000.",
        isError: true,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }]);
    }
    setIsLoading(false);
  };

  const handleMicClick = () => {
    if (!recognition) {
      alert("Your browser does not support Speech Recognition. Please try Google Chrome.");
      return;
    }

    if (isRecording) {
      recognition.stop();
      setIsRecording(false);
      return;
    }

    recognition.lang = 'en-US';
    recognition.start();
    setIsRecording(true);

    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      setInputVal(transcript);
      setIsRecording(false);
      handleSend(transcript); // auto-send
    };

    recognition.onerror = () => {
      setIsRecording(false);
    };

    recognition.onend = () => {
      setIsRecording(false);
    };
  };

  // --- Dashboard Data Prep ---
  // Get all bot responses that contain valid classification data
  const trackedResponses = messages.filter(m => m.sender === 'bot' && m.raw_emotion);
  
  // Aggregate Emtions for Pie Chart
  const emotionCounts = {};
  trackedResponses.forEach(m => {
    emotionCounts[m.raw_emotion] = (emotionCounts[m.raw_emotion] || 0) + 1;
  });

  const pieData = {
    labels: Object.keys(emotionCounts).map(l => l.charAt(0).toUpperCase() + l.slice(1)),
    datasets: [
      {
        data: Object.values(emotionCounts),
        backgroundColor: Object.keys(emotionCounts).map(l => emotionColors[l] || '#fff'),
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.1)'
      }
    ]
  };

  const commonChartOptions = {
    responsive: true,
    plugins: {
      legend: { labels: { color: '#94a3b8' } }
    }
  };

  // Timeline Data for Line Chart
  const timelineLabels = trackedResponses.map((_, i) => `Msg ${i+1}`);
  const joyData = trackedResponses.map(m => m.confidences['joy'] || 0);
  const sadnessData = trackedResponses.map(m => m.confidences['sadness'] || 0);
  const angerData = trackedResponses.map(m => m.confidences['anger'] || 0);

  const lineData = {
    labels: timelineLabels,
    datasets: [
      {
        label: 'Joy',
        data: joyData,
        borderColor: emotionColors['joy'],
        tension: 0.4
      },
      {
        label: 'Sadness',
        data: sadnessData,
        borderColor: emotionColors['sadness'],
        tension: 0.4
      },
      {
        label: 'Anger',
        data: angerData,
        borderColor: emotionColors['anger'],
        tension: 0.4
      }
    ]
  };

  return (
    <div className="app-container">
      {/* LEFT: Interaction Panel */}
      <div className="chat-panel">
        <div className="panel-header">
          <Activity color="#3b82f6" />
          <h2>Deep Emotion Chat</h2>
        </div>
        
        <div className="chat-messages">
          {messages.map(msg => (
            <div key={msg.id} className={`message ${msg.sender}`}>
              <div className="msg-text">{msg.text}</div>
              
              {/* If Bot and has Explanation data */}
              {msg.explanation && Object.keys(msg.explanation).length > 0 && (
                <div className="explain-box">
                  <div style={{fontSize: '0.8rem', color: '#94a3b8', marginBottom: '8px'}}>Model Explainability (Ablation Score > 0):</div>
                  {Object.entries(msg.explanation).map(([word, score]) => (
                    score > 0 ? (
                      <span key={word} className="explain-word" style={{ opacity: Math.min(1, 0.4 + (score/100)) }}>
                        {word}: {score}
                      </span>
                    ) : null
                  ))}
                </div>
              )}

              <div className="message-meta">
                {msg.intensity && <span className="emotion-badge" style={{background: '#475569'}}>{msg.intensity} Intensity</span>}
                {msg.emotions?.map((e, idx) => (
                   <span key={idx} className="emotion-badge" style={{background: emotionColors[msg.raw_emotion] || '#3b82f6', color: '#000'}}>{e}</span>
                ))}
                <span>{msg.timestamp}</span>
              </div>
            </div>
          ))}
          {isLoading && (
            <div className="message bot" style={{ opacity: 0.7 }}>
              Analyzing deep contextual embeddings...
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        <div className="chat-input-area">
          <button className={`icon-btn ${isRecording ? 'recording' : ''}`} onClick={handleMicClick} title="Voice Input">
            <Mic size={20} />
          </button>
          
          <input 
            type="text" 
            placeholder="Type your message..."
            value={inputVal}
            onChange={(e) => setInputVal(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend()}
          />
          
          <button className="icon-btn primary" onClick={() => handleSend()} disabled={isLoading} title="Send">
            <Send size={20} />
          </button>
        </div>
      </div>

      {/* RIGHT: Visualization Dashboard */}
      <div className="dashboard-panel">
        <div className="panel-header" style={{ border: 'none', padding: '0 0 20px 0'}}>
          <Search color="#3b82f6" />
          <h2>Emotion Intel Dashboard</h2>
        </div>

        <div className="stats-grid">
           <div className="stat-card">
              <div style={{color: '#94a3b8'}}>Messages Analyzed</div>
              <div className="val">{trackedResponses.length}</div>
           </div>
           <div className="stat-card">
              <div style={{color: '#94a3b8'}}>Transformers</div>
              <div className="val" style={{fontSize: '1.2rem', marginTop: '10px'}}>Active</div>
           </div>
        </div>

        <div className="chart-container">
          <h3>Emotion Distribution (Overall)</h3>
          {trackedResponses.length > 0 ? (
            <div style={{ height: '250px', display: 'flex', justifyContent: 'center'}}>
              <Pie data={pieData} options={commonChartOptions} />
            </div>
          ) : (
            <div style={{color: '#94a3b8', textAlign: 'center', padding: '40px 0'}}>No data yet</div>
          )}
        </div>

        <div className="chart-container">
          <h3>Emotion Trend Line (History)</h3>
          {trackedResponses.length > 0 ? (
            <div style={{ height: '250px'}}>
              <Line data={lineData} options={{...commonChartOptions, maintainAspectRatio: false}} />
            </div>
          ) : (
             <div style={{color: '#94a3b8', textAlign: 'center', padding: '40px 0'}}>No data yet</div>
          )}
        </div>

      </div>
    </div>
  );
}

export default App;
