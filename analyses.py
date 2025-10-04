import pandas as pd 
import numpy as np
import os
import glob
import csv
import matplotlib.pyplot as plt
import seaborn as sns
import ipywidgets as widgets
import scipy.optimize as opt
import scipy as sp
import pingouin as pg 
import bambi as bmb
import pymc as pm
import arviz as az
import itertools
import scipy.stats as stats
from scipy.optimize import minimize 
from scipy import stats   
from scipy.stats import levene
from scipy.stats import shapiro
import statsmodels.api as sm
from statsmodels.stats import weightstats as st
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from itertools import zip_longest
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests

np.random.seed(42) 

#number of trials in learning task
n_trials = 202

#what I need to find
#average pain during task
#average pain if prediction is right
#average pain if prediction is wrong
#all fatigue eval during task
#average fatigue at each point per group
#number of right predictions per group (average)

#other things we might want to anlalyse
#Tload performance using time stim_dur

#calibration see if someone is an extreme result 



#create list for values we want later

#fatigue rating list for exp group
fatigue_rating_1_tload_group = []
fatigue_rating_2_tload_group = []
fatigue_rating_3_tload_group = []
fatigue_rating_4_tload_group = []
fatigue_rating_5_tload_group = []

#fatigue rating list for control
fatigue_rating_1_docu_group = []
fatigue_rating_2_docu_group = []
fatigue_rating_3_docu_group = [] 
fatigue_rating_4_docu_group = []
fatigue_rating_5_docu_group = []

#performance for tload
#TODO if we want to get it 
average_stim_dur = []

#pain average for each group during learning task
pain_average_docu_group = [] 
#Done
pain_average_tload_group = []

#pain average per prediction per group

pain_average_prediction_good_docu_group = []
pain_average_prediction_bad_docu_group = []

pain_average_prediction_good_tload_group = []
pain_average_prediction_bad_tload_group = []

#prediction performance per group(good preditions / total predictions)
prediction_performance_tload_group = []
prediction_performance_docu_group = []


#Find data file
#ONLY THING THAT NEEDS TO CHANGE TO RUN ON DIFFERENT PC IS DATA PATH SO INPUT PATH HERE
data_path = "C:\\Users\\user\\Desktop\\ANALYSES PAIN FATIGUE\\data"
print(data_path)
#find sub files from data files
sub_directory = glob.glob(os.path.join(data_path, 'sub-*'))
print(sub_directory)


#find tload files
for subs_dir in sub_directory:
    sub_learning_file = os.path.join(subs_dir, 'learning')
    sub_tload_file = os.path.join(subs_dir, 'Tload')
    sub_doc_file = os.path.join(subs_dir, 'documentaire')
    
    #Fatigue GROUP FIND ALL AND APPEND TO LISTS
    if os.path.exists(sub_tload_file):
        tload_files = glob.glob(os.path.join(sub_tload_file, "sub-*tload*.csv"))
        learning_fatigue_file = glob.glob(os.path.join(sub_learning_file, "sub-*painfatigue_learning*.csv"))
        print(tload_files)
        if len(tload_files) > 1:  
            tload_files = [tload_files[0]]
        
        if len(learning_fatigue_file) > 1:
            learning_fatigue_file = [learning_fatigue_file[0]]
        
        # Find VAS fatigue 1
        for tload_file in tload_files:
            with open(tload_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                fatigue_rating_index = header.index('fatigue_rating')
                first_row = next(csv_reader)
                fatigue_rating_value = first_row[fatigue_rating_index]
                fatigue_rating_1_tload_group.append(float(fatigue_rating_value))
        
        # Find VAS fatigue 2-3-4-5
        for learning_file in learning_fatigue_file:
            fatigue_rating_learning = []
            with open(learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                fatigue_rating_index = header.index('fatigue_rating')
            
                for row in csv_reader:
                    fatigue_rating_value = row[fatigue_rating_index]
                
                    if fatigue_rating_value:
                        fatigue_rating_learning.append(fatigue_rating_value)
        
            if len(fatigue_rating_learning) > 3:  # Only append if we have at least 4 values
                fatigue_rating_2_tload_group.append(float(fatigue_rating_learning[0]))
                fatigue_rating_3_tload_group.append(float(fatigue_rating_learning[1]))
                fatigue_rating_4_tload_group.append(float(fatigue_rating_learning[2]))
                fatigue_rating_5_tload_group.append(float(fatigue_rating_learning[3]))  
            else :
                 # If not enough values, append a placeholder for each missing data point
                 #THIS WHOLE THING SHOULD NOT BE NECCESSARY FOR REAL PARTICIPANTS SINCE FATIGUE EVALS ARE MANDATORY FOR END ROUTINE = TRUE
                fatigue_rating_2_tload_group.append(float(fatigue_rating_learning[0]) if len(fatigue_rating_learning) > 0 else "Na")
                fatigue_rating_3_tload_group.append(float(fatigue_rating_learning[1]) if len(fatigue_rating_learning) > 1 else 'Na')
                fatigue_rating_4_tload_group.append(float(fatigue_rating_learning[2]) if len(fatigue_rating_learning) > 2 else "Na")
                fatigue_rating_5_tload_group.append(float(fatigue_rating_learning[3]) if len(fatigue_rating_learning) > 3 else "Na")
        
        #Find average pain rating over all the experiement
        for learning_file in learning_fatigue_file :
            pain_rating = []
            with open (learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                pain_rating_index = header.index('pain_rating')

                for row in csv_reader : 
                    pain_rating_value = row[pain_rating_index]
                    if pain_rating_value :
                        pain_rating.append(float(pain_rating_value))
            pain_mean = np.mean(pain_rating)
            pain_average_tload_group.append(float(pain_mean))
        
        #Find average pain rating for correct  and incorrect predictions 
        for learning_file in learning_fatigue_file :
            pain_rating_correct = []
            pain_rating_incorrect = []
            with open (learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                pain_rating_index = header.index('pain_rating')
                prediction_correct_index = header.index('prediction_correct')
                key_pressed_index = header.index('prediction.keys')
                for row in csv_reader :
                    pain_rating_check_value = row[pain_rating_index]
                    prediction_correct_indicator = row[prediction_correct_index]
                    key_pressed_indicator = row[key_pressed_index]
                    if key_pressed_indicator =='None':
                        continue
                    if pain_rating_check_value : 
                        if prediction_correct_indicator == '1': 
                            pain_rating_correct.append(float(pain_rating_check_value))
                    
                        else : 
                            pain_rating_incorrect.append(float(pain_rating_check_value))
            pain_rating_correct_mean = np.mean(pain_rating_correct)
            pain_average_prediction_good_tload_group.append(float(pain_rating_correct_mean))
            pain_rating_incorrect_mean = np.mean(pain_rating_incorrect)
            pain_average_prediction_bad_tload_group.append(float(pain_rating_incorrect_mean))
        
        # Find performance to learning task
        for learning_file in learning_fatigue_file :
            performance_addition = []
            denominator_addition = 0
            with open (learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                prediction_correct_index = header.index('prediction_correct')
                key_pressed_index = header.index('prediction.keys')
                null_index = header.index('trials.thisIndex')

                for row in csv_reader :
                    prediction_correct_indicator = row[prediction_correct_index]
                    key_pressed_indicator = row[key_pressed_index]
                    if key_pressed_indicator =='None':
                        denominator_addition = denominator_addition + 1
                        print('Row skipped')
                        print(denominator_addition)
                        continue                     
                    if prediction_correct_indicator :
                         if prediction_correct_indicator == '1':
                             performance_addition.append(float(prediction_correct_indicator))
            sum_of_right_predictions = sum(performance_addition)
            prediction_performance = sum_of_right_predictions / (n_trials - denominator_addition)
            prediction_performance_tload_group.append(float(prediction_performance)) 
    
    
    #CONTROL GROUP FIND ALL AND APPEND TO LISTS
    elif os.path.exists(sub_doc_file):
        doc_files = glob.glob(os.path.join(sub_doc_file, "sub-*control_docu*.csv"))
        learning_docu_file = glob.glob(os.path.join(sub_learning_file, "sub-*painfatigue_learning*.csv"))
        print(doc_files)

        if len(doc_files) > 1:  
            doc_files = [doc_files[0]]
        
        if len(learning_docu_file) > 1:
            learning_docu_file = [learning_docu_file[0]]

     # Find VAS fatigue 1
        for doc_file in doc_files:
            fatigue_rating_value = []
            with open(doc_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                fatigue_rating_index = header.index('fatigue_rating')
                for row in csv_reader:
                    fatigue_rating_value = row[fatigue_rating_index]
                    if fatigue_rating_value:
                        fatigue_rating_learning.append(fatigue_rating_value)
                        fatigue_rating_1_docu_group.append(float(fatigue_rating_value))
        
        # Find VAS fatigue 2-3-4-5
        for learning_file in learning_docu_file:
            fatigue_rating_learning = []
            with open(learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                fatigue_rating_index = header.index('fatigue_rating')
            
                for row in csv_reader:
                    fatigue_rating_value = row[fatigue_rating_index]
                
                    if fatigue_rating_value:
                        fatigue_rating_learning.append(fatigue_rating_value)
        
            if len(fatigue_rating_learning) > 3:  # Only append if we have at least 4 values
                fatigue_rating_2_docu_group.append(float(fatigue_rating_learning[0]))
                fatigue_rating_3_docu_group.append(float(fatigue_rating_learning[1])) 
                fatigue_rating_4_docu_group.append(float(fatigue_rating_learning[2]))
                fatigue_rating_5_docu_group.append(float(fatigue_rating_learning[3]))
            else :
                 # If not enough values, append a placeholder for each missing data point
                 #THIS WHOLE THING SHOULD NOT BE NECCESSARY FOR REAL PARTICIPANTS SINCE FATIGUE EVALS ARE MANDATORY FOR END ROUTINE = TRUE
                fatigue_rating_2_docu_group.append(float(fatigue_rating_learning[0]) if len(fatigue_rating_learning) > 0 else "Na")
                fatigue_rating_3_docu_group.append(float(fatigue_rating_learning[1]) if len(fatigue_rating_learning) > 1 else 'Na')
                fatigue_rating_4_docu_group.append(float(fatigue_rating_learning[2]) if len(fatigue_rating_learning) > 2 else "Na")
                fatigue_rating_5_docu_group.append(float(fatigue_rating_learning[3]) if len(fatigue_rating_learning) > 3 else "Na")
    
     #Find average pain rating over all the experiement
        for learning_file in learning_docu_file :
            pain_rating = []
            with open (learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                pain_rating_index = header.index('pain_rating')

                for row in csv_reader : 
                    pain_rating_value = row[pain_rating_index]
                    if pain_rating_value :
                        pain_rating.append(float(pain_rating_value))
            pain_mean = np.mean(pain_rating)
            pain_average_docu_group.append(float(pain_mean))
        
        #Find average pain rating for correct  and incorrect predictions 
        for learning_file in learning_docu_file :
            pain_rating_correct = []
            pain_rating_incorrect = []
            with open (learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                pain_rating_index = header.index('pain_rating')
                prediction_correct_index = header.index('prediction_correct')
                key_pressed_index = header.index('prediction.keys')
                for row in csv_reader :
                    pain_rating_check_value = row[pain_rating_index]
                    prediction_correct_indicator = row[prediction_correct_index]
                    key_pressed_indicator = row[key_pressed_index]
                    if key_pressed_indicator =='None':
                        continue
                    if pain_rating_check_value : 
                        if prediction_correct_indicator == '1': 
                            pain_rating_correct.append(float(pain_rating_check_value))
                    
                        else : 
                            pain_rating_incorrect.append(float(pain_rating_check_value))
            pain_rating_correct_mean = np.mean(pain_rating_correct)
            pain_average_prediction_good_docu_group.append(float(pain_rating_correct_mean))
            pain_rating_incorrect_mean = np.mean(pain_rating_incorrect)
            pain_average_prediction_bad_docu_group.append(float(pain_rating_incorrect_mean))
        
        # Find performance to learning task
        for learning_file in learning_docu_file :
            performance_addition = []
            denominator_addition = 0
            with open (learning_file, mode='r') as file:
                csv_reader = csv.reader(file)
                header = next(csv_reader)
                prediction_correct_index = header.index('prediction_correct')
                key_pressed_index = header.index('prediction.keys')

                for row in csv_reader :
                    prediction_correct_indicator = row[prediction_correct_index]
                    key_pressed_indicator = row[key_pressed_index]
                    if key_pressed_indicator =='None':
                        denominator_addition = denominator_addition + 1
                        print(denominator_addition)
                        print('Row skipped')
                        continue
                    if prediction_correct_indicator :
                         if prediction_correct_indicator == '1':
                             performance_addition.append(float(prediction_correct_indicator))
            
            sum_of_right_predictions = sum(performance_addition)
            prediction_performance = sum_of_right_predictions / (n_trials - denominator_addition)
            prediction_performance_docu_group.append(float(prediction_performance)) 

#print all the values for fatigue group
print('prediction_performance_tload_group', prediction_performance_tload_group)
print('pain_average_prediction_good_tload_group',pain_average_prediction_good_tload_group)
print('pain_average_prediction_bad_tload_group', pain_average_prediction_bad_tload_group)
print('pain_average_tload_group',pain_average_tload_group)
print('fatigue_rating_1_tload_group',fatigue_rating_1_tload_group)
print('fatigue_rating_2_tload_group',fatigue_rating_2_tload_group)
print('fatigue_rating_3_tload_group',fatigue_rating_3_tload_group)
print('fatigue_rating_4_tload_group',fatigue_rating_4_tload_group)
print('fatigue_rating_5_tload_group',fatigue_rating_5_tload_group)


#print all the values for control group

print('fatigue_rating_1_docu_group',fatigue_rating_1_docu_group)
print('fatigue_rating_2_docu_group',fatigue_rating_2_docu_group)
print('fatigue_rating_3_docu_group', fatigue_rating_3_docu_group)
print('fatigue_rating_4_docu_group', fatigue_rating_4_docu_group)
print('fatigue_rating_5_docu_group',fatigue_rating_5_docu_group)
print('pain_average_docu_group',pain_average_docu_group)
print('pain_average_prediction_good_docu_group', pain_average_prediction_good_docu_group)
print('pain_average_prediction_bad_docu_group',pain_average_prediction_bad_docu_group)
print('prediction_performance_docu_group',prediction_performance_docu_group)


#Lets create lists for fatigue differential between rating 1 and other ratings 

fatigue_rating_diff_1_docu_array = []
fatigue_rating_diff_2_docu_array = []
fatigue_rating_diff_3_docu_array = []
fatigue_rating_diff_4_docu_array = []
fatigue_rating_diff_5_docu_array = []

fating_rating_diff_1_tload_array = []
fatigue_rating_diff_2_tload_array = []
fatigue_rating_diff_3_tload_array = []
fatigue_rating_diff_4_tload_array = []
fatigue_rating_diff_5_tload_array = []

fatigue_rating_diff_1_docu_array = np.array(fatigue_rating_1_docu_group) - np.array(fatigue_rating_1_docu_group)
fatigue_rating_diff_1_docu_group = fatigue_rating_diff_1_docu_array.tolist()

fatigue_rating_diff_2_docu_array = np.array(fatigue_rating_2_docu_group) - np.array(fatigue_rating_1_docu_group)
fatigue_rating_diff_2_docu_group= fatigue_rating_diff_2_docu_array.tolist()

fatigue_rating_diff_3_docu_array = np.array(fatigue_rating_3_docu_group) - np.array(fatigue_rating_1_docu_group)
fatigue_rating_diff_3_docu_group= fatigue_rating_diff_3_docu_array.tolist()

fatigue_rating_diff_4_docu_array = np.array(fatigue_rating_4_docu_group) - np.array(fatigue_rating_1_docu_group)
fatigue_rating_diff_4_docu_group= fatigue_rating_diff_4_docu_array.tolist()

fatigue_rating_5_diff_array = np.array(fatigue_rating_5_docu_group) - np.array(fatigue_rating_1_docu_group)
fatigue_rating_diff_5_docu_group= fatigue_rating_5_diff_array.tolist()

fatigue_rating_diff_1_tload_array = np.array(fatigue_rating_1_tload_group) - np.array(fatigue_rating_1_tload_group)
fatigue_rating_diff_1_tload_group = fatigue_rating_diff_1_tload_array.tolist()

fatigue_rating_diff_2_tload_array = np.array(fatigue_rating_2_tload_group) - np.array(fatigue_rating_1_tload_group)
fatigue_rating_diff_2_tload_group = fatigue_rating_diff_2_tload_array.tolist()

fatigue_rating_diff_3_tload_array = np.array(fatigue_rating_3_tload_group) - np.array(fatigue_rating_1_tload_group)
fatigue_rating_diff_3_tload_group = fatigue_rating_diff_3_tload_array.tolist()

fatigue_rating_diff_4_tload_array = np.array(fatigue_rating_4_tload_group) - np.array(fatigue_rating_1_tload_group)
fatigue_rating_diff_4_tload_group = fatigue_rating_diff_4_tload_array.tolist()

fatigue_rating_diff_5_tload_array = np.array(fatigue_rating_5_tload_group) - np.array(fatigue_rating_1_tload_group)
fatigue_rating_diff_5_tload_group = fatigue_rating_diff_5_tload_array.tolist()





#start plots 

#plot for prediction performance
prediction_performance_data = pd.DataFrame({'Prediction performance' : prediction_performance_tload_group + prediction_performance_docu_group,
                                            'Group' : ['Tload group'] * len(prediction_performance_tload_group) + ['Documentary group'] * len(prediction_performance_docu_group)})

plt.figure()
sns.boxplot(x='Group', hue='Group', y='Prediction performance', data = prediction_performance_data)
sns.swarmplot(x='Group', hue = 'Group', y='Prediction performance', data = prediction_performance_data, edgecolor = 'black', linewidth=1)
plt.title('Prediction performance per group')
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\Prediction_performance', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()


#plot for pain average total
pain_average_data = pd.DataFrame({'Pain average' : pain_average_tload_group + pain_average_docu_group,
                                  'Group' : ['Tload group'] * len(pain_average_tload_group) + ['Documentary group'] * len(pain_average_docu_group)})

plt.figure()
sns.boxplot(x='Group', hue='Group', y='Pain average', data = pain_average_data)
sns.swarmplot(x='Group', hue='Group', y='Pain average', data =pain_average_data, edgecolor = 'black', linewidth=1 )
plt.title('Average pain in trials')
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\Pain_average_total', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()

#Plot for pain average for predictions 

pain_prediction_average = pd.DataFrame({'Pain average' : pain_average_prediction_good_tload_group + pain_average_prediction_bad_tload_group + pain_average_prediction_good_docu_group + pain_average_prediction_bad_docu_group,
                                         'Group' : ['Tload good answers'] * len(pain_average_prediction_good_tload_group) + ['Tload wrong answers'] *len(pain_average_prediction_bad_tload_group)
                                          + ['Documentary good answers'] * len(pain_average_prediction_good_docu_group) + ['Documentary wrong answers']*len(pain_average_prediction_bad_docu_group)})

plt.figure()
sns.boxplot(x='Group', hue='Group', y='Pain average', data =pain_prediction_average)
sns.swarmplot(x='Group', hue='Group', y='Pain average', edgecolor='black', linewidth=1, data =pain_prediction_average )
plt.xticks(rotation=30, ha='right')  
plt.title('Average pain per prediction')
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\Average_pain_predictions', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()


#all pain check variability
data_list = []
plt.figure(figsize=(12,5))
for subs_dir in sub_directory:
    sub_learning_file = os.path.join(subs_dir, 'learning')
    learning_fatigue_file = glob.glob(os.path.join(sub_learning_file, "sub-*painfatigue_learning*.csv"))
    if len(learning_fatigue_file) > 1:
            learning_fatigue_file = [learning_fatigue_file[0]]
    for file in learning_fatigue_file: 
        df = pd.read_csv(file)
        participant_id = df.iloc[0]['participant']
        df.replace('null', np.nan, inplace=True)
        df['pain_rating'] = df['pain_rating'].interpolate()
        df_clean = df.dropna(subset=['trials.thisRepN'])  
        df_clean['participant'] = participant_id
        data_list.append(df_clean)

combined_data = pd.concat(data_list, ignore_index=True)

#palette = sns.color_palette("viridis", as_cmap=True)
sns.lineplot(data=combined_data, x='trials.thisRepN', y='pain_rating', hue='participant', palette='bright', alpha = 0.9)


plt.xlabel('Trials')
plt.ylabel('Pain rating')
plt.title('Pain rating for all sub')
plt.legend(title="Participant", loc='upper left', bbox_to_anchor=(1, 1))
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\All_pain', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()




#print fatigue average per group at each point

fatigue_ratings_tload = (
    fatigue_rating_1_tload_group +
    fatigue_rating_2_tload_group +
    fatigue_rating_3_tload_group +
    fatigue_rating_4_tload_group +
    fatigue_rating_5_tload_group
)

fatigue_ratings_docu = (
    fatigue_rating_1_docu_group +
    fatigue_rating_2_docu_group +
    fatigue_rating_3_docu_group +
    fatigue_rating_4_docu_group +
    fatigue_rating_5_docu_group 
)

groupe_labels_tload = (
    ['Eval 1'] * len(fatigue_rating_1_tload_group) +
    ['Eval 2'] * len(fatigue_rating_2_tload_group) +
    ['Eval 3'] * len(fatigue_rating_3_tload_group) +
    ['Eval 4'] * len(fatigue_rating_4_tload_group) +
    ['Eval 5'] * len(fatigue_rating_5_tload_group) 
)

groupe_labels_docu = (
    ['Eval 1'] *len(fatigue_rating_1_docu_group) +
    ['Eval 2'] *len(fatigue_rating_2_docu_group) +
    ['Eval 3'] *len(fatigue_rating_3_docu_group) +
    ['Eval 4'] *len(fatigue_rating_4_docu_group) +
    ['Eval 5'] *len(fatigue_rating_5_docu_group) 
)



graph_variablity_frame_tload = pd.DataFrame({
    'fatigue_rating_tload' : fatigue_ratings_tload,
    'groupes' : groupe_labels_tload,
})

graph_variablity_frame_docu = pd.DataFrame({
    'fatigue_rating_docu': fatigue_ratings_docu,
    'groupes' : groupe_labels_docu,
})



plt.figure(figsize=(10,4))

sns.lineplot(data=graph_variablity_frame_tload, x='groupes', y='fatigue_rating_tload', marker="o", ci='sd', color = 'blue', alpha = 0.5)
sns.lineplot(data=graph_variablity_frame_docu, x='groupes', y='fatigue_rating_docu', marker="o", ci='sd', color='red', alpha = 0.5)
plt.xlabel('Fatigue rating moment')
plt.ylabel('fatigue rating')
plt.title('Fatigue rating per group')
plt.legend(['Tload group', 'Standard dev','Documentary group', 'Standard dev'])
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\Average_fatigue_each_point', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()



#plot fatigue differential from point 1 

fatigue_ratings_diff_tload = (
    fatigue_rating_diff_1_tload_group +
    fatigue_rating_diff_2_tload_group +
    fatigue_rating_diff_3_tload_group +
    fatigue_rating_diff_4_tload_group +
    fatigue_rating_diff_5_tload_group
)

fatigue_ratings_diff_docu = (
    fatigue_rating_diff_1_docu_group +
    fatigue_rating_diff_2_docu_group +
    fatigue_rating_diff_3_docu_group +
    fatigue_rating_diff_4_docu_group +
    fatigue_rating_diff_5_docu_group 
)

groupe_labels_diff_tload = (
    ['Eval 1'] * len(fatigue_rating_diff_1_tload_group) +
    ['Eval 2'] * len(fatigue_rating_diff_2_tload_group) +
    ['Eval 3'] * len(fatigue_rating_diff_3_tload_group) +
    ['Eval 4'] * len(fatigue_rating_diff_4_tload_group) +
    ['Eval 5'] * len(fatigue_rating_diff_5_tload_group) 
)

groupe_labels_diff_docu = (
    ['Eval 1'] *len(fatigue_rating_diff_1_docu_group) +
    ['Eval 2'] *len(fatigue_rating_diff_2_docu_group) +
    ['Eval 3'] *len(fatigue_rating_diff_3_docu_group) +
    ['Eval 4'] *len(fatigue_rating_diff_4_docu_group) +
    ['Eval 5'] *len(fatigue_rating_diff_5_docu_group) 
)



graph_variablity_diff_frame_tload = pd.DataFrame({
    'fatigue_rating_diff_tload' : fatigue_ratings_diff_tload,
    'groupes' : groupe_labels_diff_tload,
})

graph_variablity_diff_frame_docu = pd.DataFrame({
    'fatigue_rating_diff_docu': fatigue_ratings_diff_docu,
    'groupes' : groupe_labels_diff_docu,
})



plt.figure(figsize=(10,4))

sns.lineplot(data=graph_variablity_diff_frame_tload, x='groupes', y='fatigue_rating_diff_tload', marker="o", ci='sd', color = 'blue', alpha = 0.5)
sns.lineplot(data=graph_variablity_diff_frame_docu, x='groupes', y='fatigue_rating_diff_docu', marker="o", ci='sd', color='red', alpha = 0.5)
plt.xlabel('Fatigue rating moment')
plt.ylabel('fatigue rating diffenrential')
plt.title('Fatigue rating per group')
plt.legend(['Tload group', 'Standard dev','Documentary group', 'Standard dev'])
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\Average_fatigue_diff_each_point', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()
#plot pain line plot with standard dev

data_list_tload = []
data_list_docu = []
for subs_dir in sub_directory:
    sub_learning_file = os.path.join(subs_dir, 'learning')
    sub_tload_file = os.path.join(subs_dir, 'Tload')
    sub_doc_file = os.path.join(subs_dir, 'documentaire')
    
    if os.path.exists(sub_tload_file) :
        learning_fatigue_file = glob.glob(os.path.join(sub_learning_file, "sub-*painfatigue_learning*.csv"))
        if len(learning_fatigue_file) > 1:
            learning_fatigue_file = [learning_fatigue_file[0]]
        for file in learning_fatigue_file: 
            df = pd.read_csv(file)
            participant_id = df.iloc[0]['participant']
            df.replace('null', np.nan, inplace=True)
            df['pain_rating'] = df['pain_rating'].interpolate()
            df_clean = df.dropna(subset=['trials.thisRepN'])  
            df_clean['participant'] = participant_id
            data_list_tload.append(df_clean)
    
    elif os.path.exists(sub_doc_file):
        learning_docu_file = glob.glob(os.path.join(sub_learning_file, "sub-*painfatigue_learning*.csv"))
        if len(learning_docu_file) > 1:
            learning_docu_file = [learning_docu_file[0]]
        for file in learning_docu_file: 
            df = pd.read_csv(file)
            participant_id = df.iloc[0]['participant']
            df.replace('null', np.nan, inplace=True)
            df['pain_rating'] = df['pain_rating'].interpolate()
            df_clean = df.dropna(subset=['trials.thisRepN'])  
            df_clean['participant'] = participant_id
            data_list_docu.append(df_clean)

    
    


combined_data_tload = pd.concat(data_list_tload, ignore_index=True)
average_pain_rating_per_trial_tload = combined_data_tload.groupby('trials.thisRepN')['pain_rating'].mean().reset_index()
std_dev_pain_rating_per_trial_tlaod = combined_data_tload.groupby('trials.thisRepN')['pain_rating'].std().reset_index()
stats_pain_rating_tload = pd.merge(average_pain_rating_per_trial_tload, std_dev_pain_rating_per_trial_tlaod, on='trials.thisRepN', suffixes=('_mean', '_std'))


combined_data_docu=pd.concat(data_list_docu, ignore_index=True)
average_pain_rating_per_trial_docu = combined_data_docu.groupby('trials.thisRepN')['pain_rating'].mean().reset_index()
std_dev_pain_rating_per_trial_docu = combined_data_docu.groupby('trials.thisRepN')['pain_rating'].std().reset_index()
stats_pain_rating_docu = pd.merge(average_pain_rating_per_trial_docu, std_dev_pain_rating_per_trial_docu, on='trials.thisRepN', suffixes=('_mean', '_std'))


plt.figure(figsize=(10,4))
sns.lineplot(data=stats_pain_rating_tload, x='trials.thisRepN', y='pain_rating_mean', markers=True, ci='sd',color='blue',alpha = 0.5, label = 'Tload group')
plt.fill_between(stats_pain_rating_tload['trials.thisRepN'],
                 stats_pain_rating_tload['pain_rating_mean'] - stats_pain_rating_tload['pain_rating_std'],
                 stats_pain_rating_tload['pain_rating_mean'] + stats_pain_rating_tload['pain_rating_std'],
                 color='blue', alpha=0.2, label = 'Tload SD')
sns.lineplot(data=stats_pain_rating_docu, x='trials.thisRepN', y='pain_rating_mean', markers=True, ci='sd',color='red',alpha = 0.5, label = 'Documentary group')
plt.fill_between(stats_pain_rating_docu['trials.thisRepN'],
                 stats_pain_rating_docu['pain_rating_mean'] - stats_pain_rating_docu['pain_rating_std'],
                 stats_pain_rating_docu['pain_rating_mean'] + stats_pain_rating_docu['pain_rating_std'],
                 color='red', alpha=0.2, label = 'Documentary SD')
plt.xlabel('Trials')
plt.ylabel('Pain rating')
plt.title('Average pain rating per group')
plt.legend(loc= 'upper left',bbox_to_anchor=(0.0, -0.1))
#plt.savefig('c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\Pain_Standard dev', dpi=2500, bbox_inches='tight',transparent=True)
plt.show()

#plot all tloads performance for check up 
for subs_dir in sub_directory:
    sub_tload_file = os.path.join(subs_dir, 'Tload')

    if os.path.exists(sub_tload_file) :
        tload_files = glob.glob(os.path.join(sub_tload_file, "sub-*tload*.csv"))
        
        if len(tload_files) > 1:
            tload_files = [tload_files[0]]
        
        for file in tload_files :
            df = pd.read_csv(file)
            participant_id = df.iloc[0]['participant']
            df['previous_block_score'].replace(np.nan, 0, inplace=True)
            plt.figure(figsize=(10,5))
            sns.lineplot(data=df, x='block', y='previous_block_score', color='blue', alpha=0.5, markers='o', linewidth=1)
            plt.xlabel('Block')
            plt.ylabel('Performance last block')
            plt.title(str(participant_id) + " Tload performance")
            performance_values = [0.75, 0.85]
            for y in performance_values :
                plt.axhline(y=y, color='green', linestyle='--', linewidth=1)
            #plt.savefig(f"c:\\Users\\cbant\\OneDrive\\Bureau\\pain_dis\\RD_code\\plots\\{participant_id}.png", dpi = 2500, bbox_inches='tight', transparent=True)
            plt.show()








#statistics starts here
#Inspection visuelle avant de faire nos tests + test stats


#Lets start with T-Test for prediction performance


#homogéneiété des variances



stats, p_value = levene(prediction_performance_docu_group, prediction_performance_tload_group)
print('Homogénéité des variances performance')
print(f'Levene score : {stats:.3f}')
print(f'Levene P value : {p_value:.3f}')




stats, p_value = shapiro(prediction_performance_docu_group)
print('Normalité de la distribution performance docu')
print(f'Shapiro score : {stats:.3f}')
print(f'Shapiro P value : {p_value:.3f}')

sns.histplot(prediction_performance_docu_group, kde = True)
plt.title('Normalité de la distribution performance docu')
plt.show()

stats, p_value = shapiro(prediction_performance_tload_group)
print('Normalité de la distribution performance tload')
print(f'Shapiro score : {stats:.3f}')
print(f'Shapiro P value : {p_value:.3f}')

sns.histplot(prediction_performance_tload_group, kde=True)
plt.title('Normalité de la distribution performance tload')
plt.show()

#Ttest unless something is off 



t_stat_result_performance = st.ttest_ind(prediction_performance_tload_group, prediction_performance_docu_group)
print(t_stat_result_performance)
t_value_performance = t_stat_result_performance[0]
p_value_performance = t_stat_result_performance[1]
print(f'T value performance : {t_value_performance:.3f}')
print(f'P value performance : {p_value_performance:.3f}')

#T test for pain averages 
#homogéneiété des variances first 
stats, p_value = levene(pain_average_tload_group, pain_average_docu_group)
print('Homogénéité des variances douleur moyenne trials')
print(f'Levene score : {stats:.3f}')
print(f'Levene P value : {p_value:.3f}')


#normalité distribution 
stats, p_value = shapiro(pain_average_tload_group)
print('Normalité de la distribution douleur tload')
print(f'Shapiro score : {stats:.3f}')
print(f'Shapiro P value : {p_value:.3f}')

sns.histplot(pain_average_tload_group, kde = True)
plt.title('Normalité de la distribution douleur tload')
plt.show()

stats, p_value = shapiro(pain_average_docu_group)
print('Normalité de la distribution douleur docu')
print(f'Shapiro score : {stats:.3f}')
print(f'Shapiro P value : {p_value:.3f}')

sns.histplot(pain_average_docu_group, kde=True)
plt.title('Normalité de la distribution douleur docu')
plt.show()

#Ttest unless something is off
t_stat_result_pain_average = st.ttest_ind(pain_average_tload_group,pain_average_docu_group)
print(t_stat_result_pain_average)
t_value_pain_average = t_stat_result_pain_average[0]
p_value_pain_average = t_stat_result_pain_average[1]

print(f'T value pain average : {t_value_pain_average:.3f}')
print(f'P value pain average : {p_value_pain_average:.3f}')


#Pain difference betweent prediction error and right prediction inside each group

#group docu first

t_stat_result_PE_docu = sp.stats.ttest_rel(pain_average_prediction_bad_docu_group,pain_average_prediction_good_docu_group)
t_value_PE_docu = t_stat_result_PE_docu[0]
p_value_PE_docu = t_stat_result_PE_docu[1]
print(f'T value PE docu : {t_value_PE_docu:.3f}')
print(f'P value PE docu : {p_value_PE_docu:.3f}')

#group tload

t_stat_result_PE_tload = sp.stats.ttest_rel(pain_average_prediction_bad_tload_group,pain_average_prediction_good_tload_group)
t_value_PE_tload = t_stat_result_PE_tload[0]
p_value_PE_tload = t_stat_result_PE_tload[1]
print(f'T value PE tload : {t_value_PE_tload:.3f}')
print(f'P value PE tload : {p_value_PE_tload:.3f}')


#ANOVA fatigue now 
#we need to reorganize data so that our anova can be done
#dynamic list of the participants 

subjects_docu = list(range(1, len(pain_average_docu_group) +1))
subjects_tload = list(range(1, len(pain_average_tload_group) +1))

group_docu = ['group_1'] * len(fatigue_rating_5_docu_group)
group_tload = ['group_2'] * len(fatigue_rating_5_tload_group)

docu_data_df = pd.DataFrame({
    'subject' : subjects_docu,
    'fatigue_rating_1' : fatigue_rating_1_docu_group,
    'fatigue_rating_2' : fatigue_rating_2_docu_group,
    'fatigue_rating_3' : fatigue_rating_3_docu_group,
    'fatigue_rating_4' : fatigue_rating_4_docu_group,
    'fatigue_rating_5' : fatigue_rating_5_docu_group,
    'group' : group_docu
})

tload_data_df = pd.DataFrame({
    'subject' : subjects_tload,
    'fatigue_rating_1' : fatigue_rating_1_tload_group,
    'fatigue_rating_2' : fatigue_rating_2_tload_group,
    'fatigue_rating_3' : fatigue_rating_3_tload_group,
    'fatigue_rating_4' : fatigue_rating_4_tload_group,
    'fatigue_rating_5' : fatigue_rating_5_tload_group,
    'group' : group_tload
})

df = pd.concat([docu_data_df, tload_data_df], ignore_index = True)
df_long = pd.melt(df, id_vars=['subject','group'], value_vars=['fatigue_rating_1','fatigue_rating_2','fatigue_rating_3','fatigue_rating_4','fatigue_rating_5'], var_name='time', value_name='fatigue')

model = ols('fatigue ~ C(group) * C(time) + (1|subject)', data=df_long).fit()
anova_result_fatigue = anova_lm(model, typ=2)
print(anova_result_fatigue)

#Let's find where the significance is 
pairs = list(itertools.combinations(df_long['time'].unique(), 2)) 
p_values = []

for pair in pairs:
    sub_data = df_long[df_long['time'].isin(pair)]
    model = ols('fatigue ~ C(time)', data=sub_data).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    p_values.append(anova_table['PR(>F)'][0])

#Bonferonni correction to reduce alpha 

corrected_p = multipletests(p_values, method='bonferroni')[1]
for (pair, p_val, corr_p) in zip(pairs, p_values, corrected_p):
    print(f"Comparison {pair}: raw p={p_val:.4f}, Bonferroni corrected p={corr_p:.4f}")






subjects_docu = list(range(1, len(pain_average_docu_group) +1))
subjects_tload = list(range(1, len(pain_average_tload_group) +1))

group_docu_diff = ['group_1'] * len(fatigue_rating_diff_5_docu_group)
group_tload_diff = ['group_2'] * len(fatigue_rating_diff_5_tload_group)

docu_data_diff_df = pd.DataFrame({
    'subject' : subjects_docu,
    'fatigue_rating_1' : fatigue_rating_diff_1_docu_group,
    'fatigue_rating_2' : fatigue_rating_diff_2_docu_group,
    'fatigue_rating_3' : fatigue_rating_diff_3_docu_group,
    'fatigue_rating_4' : fatigue_rating_diff_4_docu_group,
    'fatigue_rating_5' : fatigue_rating_diff_5_docu_group,
    'group' : group_docu_diff
})

tload_data_diff_df = pd.DataFrame({
    'subject' : subjects_tload,
    'fatigue_rating_1' : fatigue_rating_diff_1_tload_group,
    'fatigue_rating_2' : fatigue_rating_diff_2_tload_group,
    'fatigue_rating_3' : fatigue_rating_diff_3_tload_group,
    'fatigue_rating_4' : fatigue_rating_diff_4_tload_group,
    'fatigue_rating_5' : fatigue_rating_diff_5_tload_group,
    'group' : group_tload_diff
})

df = pd.concat([docu_data_diff_df, tload_data_diff_df], ignore_index = True)
df_long = pd.melt(df, id_vars=['subject','group'], value_vars=['fatigue_rating_1','fatigue_rating_2','fatigue_rating_3','fatigue_rating_4','fatigue_rating_5'], var_name='time', value_name='fatigue')

model = ols('fatigue ~ C(group) * C(time) + (1|subject)', data=df_long).fit()
anova_result_diff_fatigue = anova_lm(model, typ=2)
print(anova_result_diff_fatigue)

#Let's find where the significance is 
pairs = list(itertools.combinations(df_long['time'].unique(), 2)) 
p_values = []

for pair in pairs:
    sub_data = df_long[df_long['time'].isin(pair)]
    model = ols('fatigue ~ C(time)', data=sub_data).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    p_values.append(anova_table['PR(>F)'][0])

#Bonferonni correction to reduce alpha 

corrected_p = multipletests(p_values, method='bonferroni')[1]
for (pair, p_val, corr_p) in zip(pairs, p_values, corrected_p):
    print(f"Comparison {pair}: raw p={p_val:.4f}, Bonferroni corrected p={corr_p:.4f}")



#Lets do some Bayes factors T Test now 
#Performance between groups

bf_BF10_PERFORMANCE = pg.bayesfactor_ttest(t_value_performance, nx=len(prediction_performance_tload_group), ny=len(prediction_performance_docu_group), paired = False)


#Pain average between groups 

bf_BF10_PAINAVERAGE = pg.bayesfactor_ttest(t_value_pain_average, nx=len(pain_average_tload_group), ny=len(pain_average_docu_group), paired = False)

#Prediction errors 
#Docu group
bf_BF10_PE_DOCU = pg.bayesfactor_ttest(t_value_PE_docu, nx=len(pain_average_prediction_bad_docu_group), ny=len(pain_average_prediction_good_docu_group), paired = False)

#Tload group

bf_BF10_PE_TLOAD = pg.bayesfactor_ttest(t_value_PE_tload, nx=len(pain_average_prediction_bad_tload_group), ny = len(pain_average_prediction_good_tload_group), paired = False)

print(f'BF 10 Performance : {bf_BF10_PERFORMANCE:.3f}')
print(f'BF 10 Pain average : {bf_BF10_PAINAVERAGE:.3f}')
print(f'BF 10 Prediction error pain docu : {bf_BF10_PE_DOCU:.3f}')
print(f'BF 10 Prediction error pain tload: {bf_BF10_PE_TLOAD:.3f}')

#Bayes for Anova ? (I dont know how much more depth this would give to our data analysis)


#Extreme data for removal check up here
#Lets start by seeing which sub is in which group with lists 
subs_number_docu = []
subs_number_tload = []
current_number = 1
for subs_dir in sub_directory:
    sub_learning_file = os.path.join(subs_dir, 'learning')
    sub_tload_file = os.path.join(subs_dir, 'Tload')
    sub_doc_file = os.path.join(subs_dir, 'documentaire')
    if os.path.exists(sub_tload_file):
        sub_number = current_number 
        subs_number_tload.append(sub_number)
        current_number += 1
    elif os.path.exists(sub_doc_file):
        sub_number = current_number
        subs_number_docu.append(sub_number)
        current_number += 1

print(subs_number_docu)
print(subs_number_tload)

#we can create a function here to create multiple plots easily 

#def plot_distribution_z(data, participant_ids, threshold_value = 3):
#    mean = np.mean(data)
#    std_dev = np.std(data, ddof=1)
#    #creates a nice spread for the data
#    x_values = np.linspace(mean - 4 * std_dev, mean + 4 * std_dev, 1000)

#    sns.kdeplot(data, color='green', linewidth=2, label="KDE Density")

#    normal_pdf = stats.norm.pdf(x_values, mean, std_dev)
#    plt.plot(x_values, normal_pdf, 'r--', label="Fitted Normal")
#    threshold_position_positive = mean + threshold_value * std_dev
#    threshold_position_negative = mean - threshold_value * std_dev
#    plt.axvline(threshold_position_positive, color='blue', linestyle='dashed', label=f'Z = {threshold_value}')
#    plt.axvline(threshold_position_negative, color='blue', linestyle='dashed', label=f'Z = {threshold_value}')
#    plt.scatter(data, np.full_like(data, 0.01), color='black', alpha=1, label="Data Points", marker='o')
#    for i, participant_id in enumerate(participant_ids):
#        plt.annotate(participant_id, 
#                     (data[i], 0.05),  
#                     textcoords="offset points", 
#                     xytext=(0, 10),  
#                     ha='center', 
#                     fontsize=8, 
#                     rotation=0)
#    plt.ylim(0, plt.gca().get_ylim()[1]) 
#    plt.xlabel('Z')
#    plt.ylabel('Density')
#    plt.title('KDE function with Z scores')
#    plt.legend(loc= 'upper left',bbox_to_anchor=(0.0, -0.1))
#    plt.show()
   
   
#B4 calling the plots, we transorm our data into data frames so we can have 
#pain_average_tload_plotting = pd.DataFrame({'participant id': subs_number_tload,
#                                            'Pain average' : pain_average_tload_group})
#pain_average_docu_plotting = pd.DataFrame({'participant id': subs_number_docu,
#                                            'Pain average' : pain_average_docu_group})
#performance_docu_ploting = pd.DataFrame({'participant id': subs_number_docu,
#                                            'Pain average' : prediction_performance_docu_group})                                       
#performance_tload_ploting = pd.DataFrame({'participant id': subs_number_tload,
#                                            'Pain average' : prediction_performance_tload_group})
#plot_distribution_z(pain_average_tload_plotting['Pain average'], pain_average_tload_plotting['participant id'])
#plot_distribution_z(pain_average_docu_plotting['Pain average'], pain_average_docu_plotting['participant id'])
#plot_distribution_z(performance_docu_ploting['Pain average'], performance_docu_ploting['participant id'])
#plot_distribution_z(performance_tload_ploting['Pain average'], performance_tload_ploting['participant id'])



