from src.data.make_dataset import load_and_preprocess_data
from src.visualization.visualize import (
    plot_correlation_heatmap,
    plot_admission_scatter,
    plot_feature_distributions,
    plot_loss_curve,
    plot_confusion_matrix
)
from src.features.build_features import create_dummy_vars
from src.models.train_model import train_NNmodel
from src.models.predict_model import evaluate_model

from sklearn.preprocessing import MinMaxScaler

if __name__ == "__main__":
    
    try:
        # Load and preprocess the data
        data_path = "data/raw/Admission.csv"
        df = load_and_preprocess_data(data_path)

        # Plot the correlation heatmap
        plot_correlation_heatmap(df)

        # Plot GRE score vs TOEFL score
        plot_admission_scatter(df)

        # Create dummy variables and separate features and target
        X, y = create_dummy_vars(df)

        # Create train scaled data for visualization
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        # Plot feature distributions before and after scaling
        plot_feature_distributions(X, X_scaled)

        # Train the neural network model
        model, X_test_scaled, y_test = train_NNmodel(X, y)

        # Evaluate the model
        accuracy, confusion_mat = evaluate_model(model, X_test_scaled, y_test)
        print(f"Accuracy: {accuracy}")
        print(f"Confusion Matrix:\n{confusion_mat}")

        # Plot the loss curve
        plot_loss_curve(model)

        # Plot the confusion matrix
        y_pred = model.predict(X_test_scaled)
        plot_confusion_matrix(y_test, y_pred, classes=['Not Admit', 'Admit'])

    except Exception as e:
        print("Error while running the main pipeline:", e)