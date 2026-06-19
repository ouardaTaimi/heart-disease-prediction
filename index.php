<?php
session_start();
error_reporting(E_ALL);
ini_set('display_errors', 0);

$prediction_result = null;
$error_message = null;

if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    try {
        $patient_data = [
            'Age'            => (int)$_POST['age'],
            'Sex'            => (int)$_POST['sex'],
            'ChestPainType'  => (int)$_POST['chest_pain'],
            'RestingBP'      => (int)$_POST['resting_bp'],
            'Cholesterol'    => (int)$_POST['cholesterol'],
            'FastingBS'      => (int)$_POST['fasting_bs'],
            'RestingECG'     => (int)$_POST['resting_ecg'],
            'MaxHR'          => (int)$_POST['max_hr'],
            'ExerciseAngina' => (int)$_POST['exercise_angina'],
            'Oldpeak'        => (float)$_POST['oldpeak'],
            'ST_Slope'       => (int)$_POST['st_slope'],
        ];

        if ($patient_data['Age'] < 18 || $patient_data['Age'] > 120)
            throw new Exception("Age must be between 18 and 120.");
        if ($patient_data['RestingBP'] < 50 || $patient_data['RestingBP'] > 250)
            throw new Exception("Resting BP must be between 50 and 250.");
        if ($patient_data['Cholesterol'] < 0 || $patient_data['Cholesterol'] > 600)
            throw new Exception("Cholesterol must be between 0 and 600.");
        if ($patient_data['MaxHR'] < 50 || $patient_data['MaxHR'] > 250)
            throw new Exception("Max HR must be between 50 and 250.");
        if ($patient_data['Oldpeak'] < 0 || $patient_data['Oldpeak'] > 10)
            throw new Exception("Oldpeak must be between 0 and 10.");

        $python_script = dirname(__FILE__) . '/predict.py';
        if (!file_exists($python_script))
            throw new Exception("predict.py not found.");

        // ✅ FIX: Write JSON to a temp file to avoid Windows command-line encoding issues
        $temp_input  = dirname(__FILE__) . '/temp_input.json';
        $temp_output = dirname(__FILE__) . '/temp_output.json';

        file_put_contents($temp_input, json_encode($patient_data));

        // Call Python with file paths instead of inline JSON
        $command = 'python ' . escapeshellarg($python_script) . ' ' . escapeshellarg($temp_input) . ' ' . escapeshellarg($temp_output) . ' 2>&1';
        $shell_output = shell_exec($command);

        if (!file_exists($temp_output))
            throw new Exception("Python did not produce output. Shell said: " . htmlspecialchars($shell_output));

        $output = file_get_contents($temp_output);

        // Cleanup temp files
        @unlink($temp_input);
        @unlink($temp_output);

        $result = json_decode(trim($output), true);

        if (json_last_error() !== JSON_ERROR_NONE)
            throw new Exception("Invalid JSON from Python: " . htmlspecialchars(substr($output, 0, 300)));

        if (isset($result['error']))
            throw new Exception($result['error']);

        if (!isset($result['prediction']) || !isset($result['probability']))
            throw new Exception("Missing prediction fields. Got: " . htmlspecialchars(substr($output, 0, 300)));

        $prediction_result = $result;
        $_SESSION['last_prediction'] = $prediction_result;
    } catch (Exception $e) {
        $error_message = "⚠️ Error: " . htmlspecialchars($e->getMessage());
    }
}

if (isset($_GET['view_last']) && isset($_SESSION['last_prediction'])) {
    $prediction_result = $_SESSION['last_prediction'];
}
?>
<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CardioPredict | Heart Disease Assessment</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        :root {
            --primary: #e63946;
            --primary-dark: #a4161a;
            --primary-light: #f1faee;
            --success: #06d6a0;
            --text-dark: #1a1a1a;
            --text-light: #666;
            --border: #e0e0e0;
        }

        html,
        body {
            height: 100%;
            font-family: 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            color: var(--text-dark);
        }

        body {
            display: flex;
            min-height: 100vh;
        }

        .sidebar {
            width: 320px;
            background: linear-gradient(180deg, var(--primary) 0%, var(--primary-dark) 100%);
            color: white;
            padding: 60px 40px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 4px 0 20px rgba(0, 0, 0, 0.15);
        }

        .brand-icon {
            font-size: 52px;
            margin-bottom: 20px;
            animation: pulse 2s infinite;
        }

        .brand h1 {
            font-size: 30px;
            font-weight: 700;
            margin-bottom: 12px;
        }

        .brand p {
            font-size: 14px;
            opacity: 0.9;
            line-height: 1.7;
        }

        .sidebar-stats {
            margin-top: 40px;
        }

        .stat {
            background: rgba(255, 255, 255, 0.15);
            border-radius: 10px;
            padding: 14px;
            margin-bottom: 12px;
        }

        .stat-label {
            font-size: 11px;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .stat-value {
            font-size: 20px;
            font-weight: 700;
            margin-top: 4px;
        }

        .sidebar-footer {
            font-size: 12px;
            opacity: 0.7;
            border-top: 1px solid rgba(255, 255, 255, 0.2);
            padding-top: 20px;
            text-align: center;
        }

        .main-container {
            flex: 1;
            overflow-y: auto;
            padding: 40px;
            display: flex;
            justify-content: center;
            align-items: flex-start;
        }

        .content-wrapper {
            max-width: 720px;
            width: 100%;
            padding-top: 20px;
        }

        .header {
            text-align: center;
            margin-bottom: 30px;
        }

        .header h2 {
            font-size: 26px;
            margin-bottom: 8px;
            color: var(--primary);
        }

        .header p {
            color: var(--text-light);
            font-size: 14px;
        }

        .card {
            background: white;
            border-radius: 16px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.08);
            padding: 40px;
            margin-bottom: 20px;
        }

        .error-message {
            background: #fff0f0;
            border-left: 4px solid var(--primary);
            color: #c0392b;
            padding: 14px 18px;
            border-radius: 8px;
            margin-bottom: 24px;
            font-size: 14px;
        }

        /* RESULT */
        .result-box {
            border-radius: 14px;
            padding: 30px;
            text-align: center;
            margin-bottom: 30px;
            border: 2px solid var(--success);
            background: linear-gradient(135deg, #f0fff8, #e6f9f2);
            animation: fadeIn 0.5s ease;
        }

        .result-box.disease {
            border-color: var(--primary);
            background: linear-gradient(135deg, #fff0f0, #ffe0e0);
        }

        .result-icon {
            font-size: 56px;
            margin-bottom: 12px;
        }

        .result-title {
            font-size: 22px;
            font-weight: 800;
            margin-bottom: 8px;
        }

        .result-box.disease .result-title {
            color: var(--primary);
        }

        .result-box:not(.disease) .result-title {
            color: #27ae60;
        }

        .result-prob {
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 14px;
            color: var(--text-dark);
        }

        .prob-bar {
            width: 100%;
            height: 10px;
            background: #eee;
            border-radius: 5px;
            overflow: hidden;
            margin-bottom: 16px;
        }

        .prob-fill {
            height: 100%;
            border-radius: 5px;
            transition: width 1s ease;
        }

        .prob-fill.high {
            background: linear-gradient(90deg, #f39c12, #e74c3c);
        }

        .prob-fill.low {
            background: linear-gradient(90deg, #2ecc71, #27ae60);
        }

        .result-note {
            font-size: 13px;
            color: var(--text-light);
            font-style: italic;
            line-height: 1.6;
        }

        .badges {
            display: flex;
            justify-content: center;
            gap: 10px;
            margin-top: 16px;
            flex-wrap: wrap;
        }

        .badge {
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
        }

        .badge-risk-high {
            background: #fde;
            color: #c0392b;
        }

        .badge-risk-low {
            background: #e8f8f0;
            color: #27ae60;
        }

        .badge-conf {
            background: #eaf0fb;
            color: #2980b9;
        }

        /* FORM */
        .section-title {
            font-size: 13px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--primary);
            margin-bottom: 16px;
            padding-bottom: 8px;
            border-bottom: 2px solid #fde;
        }

        .form-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 18px;
            margin-bottom: 18px;
        }

        .form-row.full {
            grid-template-columns: 1fr;
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        label {
            font-size: 12px;
            font-weight: 600;
            color: #555;
            margin-bottom: 6px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        input[type="number"],
        select {
            padding: 11px 13px;
            border: 2px solid var(--border);
            border-radius: 8px;
            font-size: 14px;
            font-family: inherit;
            transition: all 0.2s;
            background: #fafafa;
            color: var(--text-dark);
        }

        input[type="number"]:focus,
        select:focus {
            outline: none;
            border-color: var(--primary);
            background: white;
            box-shadow: 0 0 0 3px rgba(230, 57, 70, 0.1);
        }

        .btn-group {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 12px;
            margin-top: 28px;
        }

        .btn-predict {
            padding: 15px;
            border: none;
            border-radius: 10px;
            font-size: 15px;
            font-weight: 700;
            cursor: pointer;
            background: linear-gradient(135deg, var(--primary), var(--primary-dark));
            color: white;
            box-shadow: 0 4px 15px rgba(230, 57, 70, 0.35);
            transition: all 0.2s;
            letter-spacing: 0.5px;
        }

        .btn-predict:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(230, 57, 70, 0.45);
        }

        .btn-reset {
            padding: 15px;
            border: 2px solid var(--border);
            border-radius: 10px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            background: white;
            color: #777;
            transition: all 0.2s;
        }

        .btn-reset:hover {
            border-color: var(--primary);
            color: var(--primary);
        }

        .disclaimer {
            margin-top: 24px;
            padding: 14px;
            background: #fffbf0;
            border-radius: 8px;
            border-left: 3px solid #f39c12;
            font-size: 12px;
            color: #7f6a00;
            line-height: 1.6;
        }

        @keyframes pulse {

            0%,
            100% {
                transform: scale(1)
            }

            50% {
                transform: scale(1.08)
            }
        }

        @keyframes fadeIn {
            from {
                opacity: 0;
                transform: translateY(-10px)
            }

            to {
                opacity: 1;
                transform: translateY(0)
            }
        }

        @media(max-width:900px) {
            body {
                flex-direction: column
            }

            .sidebar {
                width: 100%;
                padding: 30px;
                flex-direction: row;
                align-items: center
            }

            .sidebar-stats {
                display: none
            }
        }

        @media(max-width:580px) {
            .card {
                padding: 22px
            }

            .form-row {
                grid-template-columns: 1fr
            }

            .btn-group {
                grid-template-columns: 1fr
            }
        }

        #loadingOverlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(255, 255, 255, 0.85);
            backdrop-filter: blur(3px);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 9999;
        }

        .loader-box {
            text-align: center;
            color: var(--primary);
            font-weight: 700;
        }

        .spinner {
            width: 50px;
            height: 50px;
            margin: 0 auto 14px;
            border: 5px solid #fde;
            border-top-color: var(--primary);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to {
                transform: rotate(360deg);
            }
        }
    </style>
</head>

<body>

    <div class="sidebar">
        <div class="brand">
            <div class="brand-icon">❤️</div>
            <h1>CardioPredict</h1>
            <p>AI-powered heart disease risk assessment. Clinical decision support for medical professionals.</p>
            <!--   <div class="sidebar-stats">
          <div class="stat">
              <div class="stat-label">Model Accuracy</div>
              <div class="stat-value">87.5%</div>
          </div>
          <div class="stat">
              <div class="stat-label">AUC-ROC Score</div>
              <div class="stat-value">0.923</div>
          </div>
          <div class="stat">
              <div class="stat-label">Algorithm</div>
           <div class="stat-value" style="font-size:14px;">Random Forest</div>
            </div>
        </div>-->
        </div>
        <div class="sidebar-footer">
            <p>Ouarda Taimi</p>
            <!-- <p>hafssa Mbital</p>
            <p>farah elhamdaoui</p> -->
        </div>
    </div>

    <div class="main-container">
        <div class="content-wrapper">
            <div class="header">
                <h2>🩺 Patient Assessment Form</h2>
                <p>Enter patient clinical data to receive an AI-powered heart disease risk prediction</p>
            </div>

            <div class="card">

                <?php if ($error_message): ?>
                    <div class="error-message"><?= $error_message ?></div>
                <?php endif; ?>

                <?php if ($prediction_result):
                    $prob    = $prediction_result['probability'];
                    $isDis   = $prediction_result['prediction'] == 1;
                    $conf    = max($prob, 1 - $prob) * 100;
                    $probPct = $prob * 100;
                ?>
                    <div class="result-box <?= $isDis ? 'disease' : '' ?>">
                        <div class="result-icon"><?= $isDis ? '⚠️' : '✅' ?></div>
                        <div class="result-title">
                            <?= $isDis ? 'HEART DISEASE DETECTED' : 'NO HEART DISEASE DETECTED' ?>
                        </div>
                        <div class="result-prob">
                            Heart Disease Probability: <strong><?= number_format($probPct, 1) ?>%</strong>
                        </div>
                        <div class="prob-bar">
                            <div class="prob-fill <?= $isDis ? 'high' : 'low' ?>" style="width:<?= $probPct ?>%"></div>
                        </div>
                        <div class="result-note">
                            <?= $isDis
                                ? "This patient shows strong indicators of heart disease. Immediate clinical evaluation and specialist consultation is strongly recommended."
                                : "Current assessment shows no significant indicators of heart disease. Continue regular health monitoring and preventive care." ?>
                        </div>
                        <div class="badges">
                            <span class="badge <?= $isDis ? 'badge-risk-high' : 'badge-risk-low' ?>">
                                Risk: <?= $prediction_result['risk_level'] ?>
                            </span>
                            <span class="badge badge-conf">
                                AI Confidence: <?= number_format($conf, 1) ?>%
                            </span>
                        </div>
                    </div>
                <?php endif; ?>

                <form method="POST" id="patientForm">

                    <div class="section-title">👤 Patient Information</div>
                    <div class="form-row">
                        <div class="form-group">
                            <label>Age (years)</label>
                            <input type="number" name="age" min="18" max="120" required placeholder="e.g., 55">
                        </div>
                        <div class="form-group">
                            <label>Sex</label>
                            <select name="sex" required>
                                <option value="">Select...</option>
                                <option value="0">Female (F)</option>
                                <option value="1">Male (M)</option>
                            </select>
                        </div>
                    </div>

                    <div class="section-title">🫀 Cardiac Indicators</div>
                    <div class="form-row">
                        <div class="form-group">
                            <label>Chest Pain Type</label>
                            <select name="chest_pain" required>
                                <option value="">Select...</option>
                                <option value="0">ASY — Asymptomatic</option>
                                <option value="1">ATA — Atypical Angina</option>
                                <option value="2">NAP — Non-Anginal Pain</option>
                                <option value="3">TA — Typical Angina</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Resting Blood Pressure (mm Hg)</label>
                            <input type="number" name="resting_bp" min="50" max="250" required placeholder="e.g., 120">
                        </div>
                    </div>
                    <div class="form-row">
                        <div class="form-group">
                            <label>Cholesterol (mg/dl)</label>
                            <input type="number" name="cholesterol" min="0" max="600" required placeholder="e.g., 200">
                        </div>
                        <div class="form-group">
                            <label>Fasting Blood Sugar</label>
                            <select name="fasting_bs" required>
                                <option value="">Select...</option>
                                <option value="0">Normal (&lt; 120 mg/dl)</option>
                                <option value="1">High (&gt; 120 mg/dl)</option>
                            </select>
                        </div>
                    </div>

                    <div class="section-title">📈 ECG & Exercise Data</div>
                    <div class="form-row">
                        <div class="form-group">
                            <label>Resting ECG Result</label>
                            <select name="resting_ecg" required>
                                <option value="">Select...</option>
                                <option value="0">LVH — Left Ventricular Hypertrophy</option>
                                <option value="1">Normal</option>
                                <option value="2">ST — ST-T Wave Abnormality</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Maximum Heart Rate</label>
                            <input type="number" name="max_hr" min="50" max="250" required placeholder="e.g., 150">
                        </div>
                    </div>
                    <div class="form-row">
                        <div class="form-group">
                            <label>Exercise-Induced Angina</label>
                            <select name="exercise_angina" required>
                                <option value="">Select...</option>
                                <option value="0">No</option>
                                <option value="1">Yes</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Oldpeak (ST Depression)</label>
                            <input type="number" name="oldpeak" min="0" max="10" step="0.1" required placeholder="e.g., 1.5">
                        </div>
                    </div>
                    <div class="form-row full">
                        <div class="form-group">
                            <label>ST Slope</label>
                            <select name="st_slope" required>
                                <option value="">Select...</option>
                                <option value="0">Down — Downsloping</option>
                                <option value="1">Flat — Flat</option>
                                <option value="2">Up — Upsloping</option>
                            </select>
                        </div>
                    </div>

                    <div class="btn-group">
                        <button type="submit" class="btn-predict">❤️ &nbsp; RUN PREDICTION</button>
                        <button type="reset" class="btn-reset">🔄 Clear</button>
                    </div>
                </form>

                <div class="disclaimer">
                    ⚕️ <strong>Medical Disclaimer:</strong> This tool is for educational and research purposes only.
                    It does not constitute medical advice. Always consult a qualified healthcare professional for diagnosis and treatment.
                </div>
            </div>
        </div>
    </div>

    <script>
        window.addEventListener('load', function() {
            <?php if ($prediction_result): ?>
                document.querySelector('.result-box').scrollIntoView({
                    behavior: 'smooth',
                    block: 'center'
                });
            <?php endif; ?>
        });
    </script>
    <script>
        document.getElementById('patientForm').addEventListener('submit', function() {
            var prevResult = document.querySelector('.result-box');
            if (prevResult) prevResult.style.display = 'none';

            var overlay = document.createElement('div');
            overlay.id = 'loadingOverlay';
            overlay.innerHTML = `
        <div class="loader-box">
            <div class="spinner"></div>
            <p>Analyzing patient data...</p>
        </div>`;
            document.body.appendChild(overlay);
        });
    </script>
</body>

</html>