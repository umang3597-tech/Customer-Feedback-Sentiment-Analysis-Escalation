# SupportPulse model card
Selected on validation macro F1: SGD Logistic Classifier.
Held-out results: {'accuracy': 0.8261964735516373, 'macro_f1': 0.8261788277398108, 'negative_precision': 0.8217821782178217, 'negative_recall': 0.8341708542713567, 'roc_auc': 0.9107913303893203, 'average_precision': 0.8919171687348081}.
Negative escalation threshold: 0.35, optimized on validation F2; separate prediction cutoff .5.
Only English product/restaurant review sentiment; no neutral class or true support outcome. High negative probability triggers human review, not automatic action.
