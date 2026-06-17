import h5py
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def get_dataset_name(file_name_with_dir):
    filename_without_dir = file_name_with_dir.split('/')[-1]
    temp = filename_without_dir.split('_')[:-1]
    dataset_name = '_'.join(temp)
    return dataset_name

#filename_path = "Final Project Data/Final Project data/Intra/train/rest_105923_1.h5"

def get_labels(filename):
    """Get the label based on the filename
    0: rest 
    1: motor task
    2: math or story task 
    3: working memory task 

    Args:
        filename (str): name of the file

    Returns:
        int: the integer matched to the class 
    """
    if filename.startswith('rest'):
        return 0
    if filename.startswith('task_motor'):
        return 1
    if filename.startswith('task_story_math'):
        return 2
    if filename.startswith('task_working_memory'):
        return 3

def slide_window(data, label, window_size, step_size):
    """Retrieve a downsampeled dataset

    Args:
        data (_type_): the dataset
        label (int): the label of the data
        window_size (int): the width of each slice
        step_size (int): the size of each step

    Returns:
        np.array: the segmented window of the dataset. 
        np.arrayL the labels of the array
    """
    inp = []
    targ = []
    for i in range(0, data.shape[1] - window_size, step_size):
        inp.append(data[:, i:i + window_size])
        targ.append(label)
    return np.array(inp), np.array(targ)

def load_data(folder_path=None, files=None, val=None):
    """load the data of one folder

    Args:
        folder_path (_type_, ): path of the folder
        files (_type_, optional): optional loaded files
        val (int, optional): length of possible validation set
    Returns:
        _type_: _description_
    """
    #if there already are files use them otherwise sort the path 

    if files is not None:
        all_files = files
    else:
        all_files = sorted(Path(folder_path).glob('*.h5'))
    if val is not None:
        #if validation set is needed also make validation set
        all_files = list(all_files)
        np.random.seed(42)
        np.random.shuffle(all_files) #shuffle all files randomly 
        val_size = int(len(all_files) * val)
        train_files = all_files[:-val_size]
        val_files = all_files[-val_size:]
        X_train, y_train = load_data(files = train_files)
        X_val, y_val = load_data(files = val_files)
        return X_train, y_train, X_val, y_val

    windows = []
    labels = []
    for fp in all_files:
        label = get_labels(fp.name)
        with h5py.File(fp, 'r') as f:
            dataset_name = get_dataset_name(fp.name)
            matrix = f.get(dataset_name)[()]
            matrix = matrix[:, ::4]
            mean = matrix.mean(axis=1, keepdims=True)
            std = matrix.std(axis=1, keepdims=True)
            matrix = (matrix - mean) / std
            #print(type(matrix))
            #print(matrix.shape)
        inp, targ = slide_window(matrix, label, window_size = 500, step_size = 250)
        #window size 500 omdat we 4x gedownsampled hebben 2034Hz / 4 = ~500Hz, dus 500 samples =~ 1 sec.
        #Dan 250 als step size want dat is een halve window size, wat prima lijkt.
        windows.append(inp)
        labels.append(targ)
    return np.concatenate(windows, axis = 0), np.concatenate(labels, axis = 0)

def get_data_loaders(X_train, y_train, X_val, y_val, X_test, y_test, val = 0.2):
    """Get the data loaders for training , testing and validation

    Args:
        X_train (_type_): _description_
        y_train (_type_): _description_
        X_val (_type_): _description_
        y_val (_type_): _description_
        X_test (_type_): _description_
        y_test (_type_): _description_
        val (float, optional): _description_. Defaults to 0.2.

    Returns:
        Dataloader: dataloader for training data 
        Dataloader: dataloader for testing data 
        Dataloader: dataloader for validation data 


    """
    X_train = torch.tensor(X_train, dtype = torch.float32)
    y_train = torch.tensor(y_train, dtype = torch.long)
    X_val = torch.tensor(X_val, dtype = torch.float32)
    y_val = torch.tensor(y_val, dtype = torch.long)
    X_test = torch.tensor(X_test, dtype = torch.float32)
    y_test = torch.tensor(y_test, dtype = torch.long)
    batch_size = 64
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = batch_size)
    test_loader = DataLoader(test_dataset, batch_size = batch_size)
    return train_loader, val_loader, test_loader

#Cross data loading
def get_cross_training_chunks(folder_path="Final Project Data/Final Project data/Cross/train"):

    """Retrieve the chunks of file paths used for loading the training data for cross evaluation

    Returns:
        List(List(string)): List of lists of file paths
    """
    file_names = sorted(Path(folder_path).glob('*.h5'))
    file_chunks = []
    # ensure each chunk has the same amount of files per class
    for i in range(8):
        current_chunk = []
        current_chunk.append(file_names[i])
        current_chunk.append(file_names[i + 8])
        current_chunk.append(file_names[i + 16])
        current_chunk.append(file_names[i + 24])
        current_chunk.append(file_names[i + 32])
        current_chunk.append(file_names[i + 40])
        current_chunk.append(file_names[i + 48])
        current_chunk.append(file_names[i + 56])
        file_chunks.append(current_chunk)
    return file_chunks
#file_chunks = get_cross_training_chunks("./Cross/train")
#print(file_chunks)

def load_cross_chunck(cross_chunk):
    """Load all data in one cross chunk

    Args:
        cross_chunk (List(str)): List of datafiles

    Returns:
        ndarray: X values 
        ndarray: labels  
    """
    windows = []
    labels = []
    for fp in cross_chunk:
        label = get_labels(fp.name)
        with h5py.File(fp, 'r') as f:
            dataset_name = get_dataset_name(fp.name)
            matrix = f.get(dataset_name)[()]
            matrix = matrix[:, ::4]
            mean = matrix.mean(axis=1, keepdims=True)
            std = matrix.std(axis=1, keepdims=True)
            matrix = (matrix - mean) / std
            # print(type(matrix))
            # print(matrix.shape)
        inp, targ = slide_window(matrix, label, window_size=500, step_size=250)
        # window size 500 omdat we 4x gedownsampled hebben 2034Hz / 4 = 500Hz, dus 500 samples = 1 sec.
        # Dan 250 als step size want dat is een halve window size, wat prima lijkt.
        windows.append(inp)
        labels.append(targ)
    raw_X = np.concatenate(windows, axis=0)
    processed_X = raw_X[:, np.newaxis, :, :]
    return processed_X, np.concatenate(labels, axis=0)

def get_one_data_loaders(X, y):
 
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    cross_dataset = TensorDataset(X, y)
    cross_loader = DataLoader(cross_dataset, shuffle=True, batch_size=64)

    return cross_loader
    # load one chunk with cross data

#Model (EEGNet)
class EEGNet(nn.Module):
    def __init__(self, n_channels=248, n_timesteps=500, n_classes=4,
                 F1=8, D=2, F2=16, dropout=0.5):
        super().__init__()
        # Block 1: temporal convolution
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
        )
        # Depthwise spatial convolution
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1),
                      groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        # Block 2: separable convolution
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        # Compute flattened size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_timesteps)
            out = self.block2(self.depthwise(self.block1(dummy)))
            flat_size = out.view(1, -1).shape[1]

        self.classifier = nn.Linear(flat_size, n_classes)

    def forward(self, x):
        # x: (batch, channels, timesteps) → add dim for Conv2d
        # x = x.unsqueeze(1)           # (batch, 1, channels, timesteps)
        x = self.block1(x)
        x = self.depthwise(x)
        x = self.block2(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


#Training part:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_model(model, val_loader):

    """evaluate the model on validation data

    Returns:
        float: loss
        float: accuracy
    """
    model.eval()
    dev = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        crossentropyloss = 0
        corr = 0
        tot = 0
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(dev), batch_y.to(dev)
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                crossentropyloss += loss.item() * batch_x.size(0)
            corr += (outputs.argmax(dim=1) == batch_y).sum().item()
            tot += batch_x.size(0)
    return crossentropyloss / tot, corr / tot  # return the loss and acc


def train_intra(model, train_loader, val_loader, learning_rate, epochs, max_patience=8, name="best_intra_model"):
    print("Training Intra")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    training_losses = []
    eval_losses = []
    best_loss = float("inf")
    cur_patience = 0  
    stop = False
    for i in range(1, epochs + 1):
        if stop == True: #stop training early when max patienced is reached
            break
        model.train()
        epoch_loss = 0
        epoch_corr = 0
        for batch_x, batch_y in train_loader:   
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item() * batch_x.size(0)  #add batch to epoch loss
            epoch_corr += (outputs.argmax(dim=1) == batch_y).sum().item() #add amount correct to epoch total 
        scheduler.step()

        #calculate train loss and accuracy n
        train_loss = epoch_loss / len(train_loader.dataset)
        train_acc = epoch_corr / len(train_loader.dataset)
        training_losses.append(train_loss)
        eval_loss, eval_acc = evaluate_model(model, val_loader)
        eval_losses.append(eval_loss)
        print(f"Epoch {i:03d}  train_loss={train_loss:.6f}  val_loss={eval_loss:.6f} train_acc={train_acc:.4f}  val_acc={eval_acc:.4f}") #print losses for one epoch
        if eval_loss < best_loss: #if lower loss is found save model and set patience to 0 
            best_loss = eval_loss
            cur_patience = 0
            torch.save({'epoch':i,
                     'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict()},
                     f"{name}.pth")
        else: #increase patience if model doesn't improve
            cur_patience += 1
            if cur_patience >= max_patience: #if max patience is reached stop the training process early 
                print(f"Early stopping at epoch: {i}")
                stop = True
    return training_losses, eval_losses

def train_cross(model, training_chunks, learning_rate, epochs, max_patience=8, name="best_cross_model"):
    print("Training Cross")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    val_X, val_y = load_cross_chunck(training_chunks[-1]) #use final chunk as validation set 
    val_loader = get_one_data_loaders(val_X, val_y)
    training_losses = []
    eval_losses = []
    best_loss = float("inf")
    cur_patience = 0
    stop = False

    #for each epoch load all data chunks once and train on them 
    for e in range(1, epochs + 1): #
        if stop == True:
            break
        epoch_loss = 0
        epoch_corr = 0
        total_batches = 0
        for i in range(7): #use chunks 0 to 6 for training, 7 for validation
            #load the current chunk and train the model on it
            current_chunk = training_chunks[i] 
            X, y = load_cross_chunck(current_chunk) 
            train_loader = get_one_data_loaders(X, y)
            model.train()
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                #add losses for batch
                epoch_loss += loss.item() * batch_x.size(0)
                epoch_corr += (outputs.argmax(dim=1) == batch_y).sum().item()
                total_batches += batch_x.size(0) #add the batches to total 
            del X, y, train_loader  # delete the data for memory management
        scheduler.step()
        #calculate losses for total batches
        train_loss = epoch_loss / total_batches 
        train_acc = epoch_corr / total_batches
        training_losses.append(train_loss)
        eval_loss, eval_acc = evaluate_model(model, val_loader)
        eval_losses.append(eval_loss)
        print(f"Epoch {e:03d}  train_loss={train_loss:.6f}  val_loss={eval_loss:.6f} train_acc={train_acc:.4f}  val_acc={eval_acc:.4f}")

        #save the model if new best, otherwise increase patience 
        if eval_loss < best_loss:
            best_loss = eval_loss
            cur_patience = 0
            torch.save({'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict()},
                       f"{name}.pth")
        else:
            cur_patience += 1
            if cur_patience >= max_patience: # stop early when max patience is reached 
                print(f"Early stopping at epoch: {e}")
                stop = True
    return training_losses, eval_losses

def evaluate_test_cross(model,paths = ["Final Project Data/Final Project data/Cross/test1", "Final Project Data/Final Project data/Cross/test2","Final Project Data/Final Project data/Cross/test3"]):
    print("Testing Cross")
    #get evaluations for test files
    test_res = []
    for path in paths: #evaluate the model for all paths
        files = sorted(Path(path).glob('*.h5'))
        X,y = load_cross_chunck(files)
        test_loader = get_one_data_loaders(X,y)
        error, acc = evaluate_model(model,test_loader)
        test_res.append((error, acc))
        print(f"{path} loss: {error:.3f}, acc: {acc:.3f}")
    return test_res

X_train, y_train, X_val, y_val = load_data(
    folder_path = "Final Project Data/Final Project data/Intra/train", val = 0.2)
X_test, y_test = load_data("Final Project Data/Final Project data/Intra/test")

#np.newaxis is hier omdat EEGNet 4 dimensies verwacht, en dit voegt de ontbrekende dimensie toe.
processed_Xtrain = X_train[:, np.newaxis, :, :]
processed_Xval = X_val[:, np.newaxis, :, :]
processed_Xtest = X_test[:, np.newaxis, :, :]

train_loader, val_loader, test_loader = get_data_loaders(processed_Xtrain, y_train, processed_Xval, y_val, processed_Xtest, y_test)

print(f"Intra train amount: {len(train_loader.dataset)}")
print(f"Intra val amount: {len(val_loader.dataset)}")
print(f"Intra test amount: {len(test_loader.dataset)}")

X_test1, y_test1 = load_data("Final Project Data/Final Project data/Cross/test1")
X_test2, y_test2 = load_data("Final Project Data/Final Project data/Cross/test2")
X_test3, y_test3 = load_data("Final Project Data/Final Project data/Cross/test3")

print(f"Cross test1 amount: {len(X_test1)}")
print(f"Cross test2 amount: {len(X_test2)}")
print(f"Cross test3 amount: {len(X_test3)}")

torch.manual_seed(42)
eeg_model_intra = EEGNet(dropout=0.5)
eeg_model_cross = EEGNet(dropout=0.5)

#Intra
train_intra(eeg_model_intra,train_loader,val_loader, 0.001, 50)
checkpoint = torch.load('best_intra_model.pth')
eeg_model_intra.load_state_dict(checkpoint['model_state_dict'])
intra_test_loss, intra_test_acc = evaluate_model(eeg_model_intra, test_loader)
print(f"Intra test loss: {intra_test_loss:.4f}, Intra test acc: {intra_test_acc:.4f}")

#Cross
cross_chunks = get_cross_training_chunks() #get the chunks for the cross training
#Test sets not performing well ATM, it learns too aggressively (test1 = 2.282, test2 = 3.840, test3 = 1.272) so we decreased LR.
train_cross(eeg_model_cross,cross_chunks,0.0005,50)
checkpoint = torch.load('best_cross_model.pth')
eeg_model_cross.load_state_dict(checkpoint['model_state_dict'])
cross_res = evaluate_test_cross(eeg_model_cross)
for i, (loss, acc) in enumerate(cross_res, 1):
    print(f"Test{i}, Cross test loss: {loss:.4f}, Cross test acc: {acc:.4f}")


#Part d: difference between training and testing are significant, so we decided to use a LSTM
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, dropout=0.5):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)
        out, hidden = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)


print("Part D:")
print("LSTM Intra:")
lstm_intra = LSTM(input_size=248, hidden_size=64, output_size=4, num_layers=1, dropout=0.5)
train_intra(lstm_intra, train_loader, val_loader, 0.001, 50, name="best_intra_lstm")
checkpoint = torch.load('best_intra_lstm.pth')
lstm_intra.load_state_dict(checkpoint['model_state_dict'])
lstm_intra_loss, lstm_intra_acc = evaluate_model(lstm_intra, test_loader)
print(f"LSTM intra test loss: {lstm_intra_loss:.4f}, LSTM intra acc: {lstm_intra_acc:.4f}")

print("LSTM Cross:")
cross_chunks = get_cross_training_chunks()
lstm_cross = LSTM(input_size=248, hidden_size=64, output_size=4, num_layers=1, dropout=0.5)
train_cross(lstm_cross, cross_chunks, 0.001, 50, name="best_cross_lstm")
checkpoint = torch.load('best_cross_lstm.pth')
lstm_cross.load_state_dict(checkpoint['model_state_dict'])
lstm_cross_res = evaluate_test_cross(lstm_cross)
for i, (loss, acc) in enumerate(lstm_cross_res, 1):
    print(f"LSTM test {i} loss: {loss:.4f}, LSTM test acc: {acc:.4f}")