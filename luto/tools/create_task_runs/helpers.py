# Copyright 2025 Bryan, B.A., Williams, N., Archibald, C.L., de Haan, F., Wang, J., 
# van Schoten, N., Hadjikakou, M., Sanson, J.,  Zyngier, R., Marcos-Martinez, R.,  
# Navarro, J.,  Gao, L., Aghighi, H., Armstrong, T., Bohl, H., Jaffe, P., Khan, M.S., 
# Moallemi, E.A., Nazari, A., Pan, X., Steyl, D., and Thiruvady, D.R.
#
# This file is part of LUTO2 - Version 2 of the Australian Land-Use Trade-Offs model
#
# LUTO2 is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# LUTO2 is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# LUTO2. If not, see <https://www.gnu.org/licenses/>.

import re, json, time
import shutil, itertools, subprocess, zipfile
import pandas as pd
import matplotlib.pyplot as plt

from tqdm.auto import tqdm
from typing import Literal
from pathlib import Path
from joblib import delayed, Parallel
from matplotlib import patches

from luto import settings
from luto.tools.create_task_runs.parameters import EXCLUDE_DIRS, HATCH_PATTERNS, SERVER_PARAMS, PLOT_COL_WIDTH

LUTO_ROOT = Path(__file__).resolve().parents[3]


def get_settings_df(task_root_dir:str) -> pd.DataFrame:
    '''
    Save the default settings file to a datafram.
    '''

    # Save the settings template to the root task folder
    if not Path(task_root_dir).exists():
        Path(task_root_dir).mkdir(parents=True, exist_ok=True)
    
    # Get the settings from luto.settings
    with open(Path(LUTO_ROOT) / 'luto/settings.py', 'r') as file, \
         open(f'{task_root_dir}/non_str_val.txt', 'w') as non_str_val_file:
        
        # Regex patterns that matches variable assignments from settings
        lines = file.readlines()
        parameter_reg = re.compile(r"^(\s*[A-Z].*?)\s*=") # Keys are uppercase and start with a letter
        settings_keys = [match[1].strip() for line in lines if (match := parameter_reg.match(line))]

        # Reorder the settings dictionary to match the order in the settings.py file
        settings_dict = {name: value for name, value in vars(settings).items() if name.isupper()}
        settings_dict = {key: settings_dict[key] for key in settings_keys if key in settings_dict}

        # Write the non-string values to a file; this helps to evaluate the settings later
        for k, v in settings_dict.items():
            if not isinstance(v, str):
                non_str_val_file.write(f'{k}\n')

    # Create a template for custom settings
    settings_df = pd.DataFrame({k:[v] for k,v in settings_dict.items()}).T.reset_index()
    settings_df.columns = ['Name','Default_run']
    settings_df = settings_df.map(str)    
         
    return settings_df



def get_grid_search_param_df(grid_dict:dict) -> pd.DataFrame:
    '''
    Permutate the grid search parameters and save them to a datafram.
    '''
    # Create a list of dictionaries with all possible permutations
    grid_dict = {k: [str(i) for i in v] for k, v in grid_dict.items()}
    keys, values = zip(*grid_dict.items())
    permutations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    # Save the grid search parameters to the root task folder
    permutations_df = pd.DataFrame(permutations)
    permutations_df.insert(0, 'run_idx', [i for i in range(1, len(permutations_df) + 1)])

    # Report the grid search parameters
    print(f'Grid search template has been created with {len(permutations_df)} permutations!')
    for k, v in grid_dict.items():
        if len(v) > 1:
            print(f'    {k:<50} : {len(v)} values')
    
    return permutations_df
    

def update_settings(settings_dict:dict, job_name:str):
    '''
    Update the task run settings with parameters for the server, and change the data path to absolute path.
    E.g. job name, input directory, raw data directory, and threads.
    '''
    settings_dict['JOB_NAME'] = job_name
    # Resolve INPUT_DIR and RAW_DATA relative to LUTO_ROOT (not cwd) so that
    # create_task_runs can be called from any working directory. Stored as
    # POSIX paths (forward slashes) so settings.py is portable to Linux.
    for key in ('INPUT_DIR', 'RAW_DATA'):
        p = Path(settings_dict[key])
        if not p.is_absolute():
            p = Path(LUTO_ROOT) / p
        settings_dict[key] = p.resolve().as_posix()
    # A run writes into its own output/ folder, as the master writes into its own: an OUTPUT_DIR inside the master
    # repository is written relative to it, and the run's settings.py anchors it to the run folder (write_settings)
    output_dir = Path(settings_dict['OUTPUT_DIR'])
    if output_dir.is_relative_to(LUTO_ROOT):
        settings_dict['OUTPUT_DIR'] = output_dir.relative_to(LUTO_ROOT).as_posix()
    settings_dict['THREADS'] = settings_dict['NCPUS']

    return settings_dict


def get_grid_search_settings_df(task_root_dir:str, settings_df:pd.DataFrame, grid_search_param_df:pd.DataFrame) -> pd.DataFrame:
    '''
    Loop through the grid search parameters and create a settings template for each run.
    '''
    
    template_grid_search = settings_df.copy()
    task_dir = Path(task_root_dir).name

    # Loop through the permutations DataFrame and create new columns with updated settings
    run_settings_dfs = []
    for _, row in grid_search_param_df.iterrows():
        settings_dict = template_grid_search.set_index('Name')['Default_run'].to_dict()
        settings_dict.update(row.to_dict())
        settings_dict = update_settings(settings_dict, f'run_{row["run_idx"]:04}')
        run_settings_dfs.append(pd.Series(settings_dict, name=f'Run_{row['run_idx']:04}'))
    
    template_grid_search = pd.concat(run_settings_dfs, axis=1).reset_index(names='Name')
    template_grid_search.to_csv(f'{task_root_dir}/grid_search_template.csv', index=False)
    
    grid_search_param_df = grid_search_param_df.loc[:, grid_search_param_df.nunique() > 1]
    grid_search_param_df.to_csv(f'{task_root_dir}/grid_search_parameters_unique.csv', index=False)

    return template_grid_search



def copy_folder_custom(source, destination, ignore_dirs=None):
    ignore_dirs = set() if ignore_dirs is None else set(ignore_dirs)
    Path(destination).mkdir(parents=True, exist_ok=True)
    jobs = []
    for item in (path.name for path in Path(source).iterdir()):
        if item in ignore_dirs: continue   
        s = Path(source) / item
        d = Path(destination) / item
        jobs += copy_folder_custom(s, d) if Path(s).is_dir() else [(s, d)]
    return jobs   

def create_run_folders(task_root_dir:str, col:str, n_workers:int):
    src_dir = LUTO_ROOT
    dst_dir = f'{task_root_dir}/{col}'
    # Copy the files from the source to the destination
    from_to_files = copy_folder_custom(src_dir, dst_dir, EXCLUDE_DIRS)
    Parallel(n_jobs=n_workers)(delayed(shutil.copy2)(s, d) for s, d in from_to_files)
    # Create an output folder for the task
    Path(f'{dst_dir}/output').mkdir(parents=True, exist_ok=True)
    
    
def submit_task(task_root_dir:str, col:str, mode:Literal['single','cluster']='cluster', max_concurrent_tasks:int=300):
    _bash_scripts = Path(LUTO_ROOT) / 'luto/tools/create_task_runs/bash_scripts'

    # Deposit the run scripts; needed regardless of mode or platform (Windows/Linux)
    shutil.copyfile(Path(_bash_scripts) / 'python_script.py', f'{task_root_dir}/{col}/python_script.py')
    shutil.copyfile(Path(_bash_scripts) / 'cmd.sh',           f'{task_root_dir}/{col}/cmd.sh')

    if mode == 'single':
        # User executes each run manually
        return

    # Wait until the number of running jobs is less than max_concurrent_tasks.
    # Cap the total wait at 24 h to avoid silent infinite hangs.
    _wait_deadline = time.time() + 86400
    while True:
        try:
            running_jobs = int(subprocess.run('qselect | wc -l', shell=True, capture_output=True, text=True).stdout.strip())
        except Exception as e:
            print(f"Error checking running jobs: {e}")
            running_jobs = 0
        if running_jobs < max_concurrent_tasks:
            break
        if time.time() > _wait_deadline:
            raise TimeoutError(
                f"Timed out waiting for a free slot after 24 h "
                f"({running_jobs} jobs still running, limit {max_concurrent_tasks})"
            )
        print(f"Max concurrent tasks reached ({running_jobs}/{max_concurrent_tasks}), waiting to submit {col}...")
        time.sleep(10)

    TASK_CMD_TIMEOUT = 120
    with open(f'{task_root_dir}/{col}/run_std.log', 'w') as std_file, \
         open(f'{task_root_dir}/{col}/run_err.log', 'w') as err_file:
        try:
            subprocess.run(
                ['bash', 'cmd.sh'],
                cwd=f'{task_root_dir}/{col}',
                stdout=std_file, stderr=err_file,
                check=True,
                timeout=TASK_CMD_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError(
                f"cmd.sh for '{col}' did not finish within {TASK_CMD_TIMEOUT} s. "
                f"Check {task_root_dir}/{col}/run_err.log for details."
            )

    
def write_settings(task_dir:str, settings_dict:dict):
    with open(Path(LUTO_ROOT) / 'luto/settings.py', 'r') as src:
        src_text = src.read()

    # Reorder settings_dict to match the original settings.py key order
    parameter_reg = re.compile(r"^(\s*[A-Z].*?)\s*=")
    src_key_order = [m[1].strip() for line in src_text.splitlines() if (m := parameter_reg.match(line))]
    settings_dict = {k: settings_dict[k] for k in src_key_order if k in settings_dict} | \
                    {k: v for k, v in settings_dict.items() if k not in src_key_order}

    # Sync AG_MANAGEMENTS renewable entries from RENEWABLES_OPTIONS.
    # write_settings flattens all values to literals, breaking the dynamic link
    # in settings.py. Values are already evaluated here (via non_str_val.txt).
    for re_type, enabled in settings_dict['RENEWABLES_OPTIONS'].items():
        if re_type in settings_dict['AG_MANAGEMENTS']:
            settings_dict['AG_MANAGEMENTS'][re_type] = enabled

    with open(f'{task_dir}/luto/settings.py', 'w') as file:
        for k, v in settings_dict.items():
            if isinstance(v, str):
                file.write(f'{k}="{v}"\n')
            else:
                file.write(f'{k}={v}\n')
        # As in luto/settings.py: a relative directory is relative to the run folder (this copy of the repository)
        file.write('\n'
                   'import pathlib\n'
                   '_repository = pathlib.Path(__file__).resolve().parents[1]\n'
                   'INPUT_DIR = (_repository / INPUT_DIR).resolve().as_posix()\n'
                   'OUTPUT_DIR = (_repository / OUTPUT_DIR).resolve().as_posix()\n'
                   'RAW_DATA = (_repository / RAW_DATA).resolve().as_posix()\n')
        
                
def write_terminal_vars(task_dir:str, col:str, settings_dict:dict):
    lines = []
    for key, value in settings_dict.items():
        if key not in SERVER_PARAMS:
            continue
        if isinstance(value, str):
            lines.append(f'export {key}="{value}"\n')
        else:
            lines.append(f'export {key}={value}\n')
    # newline='\n' avoids Windows CRLF translation — task_param.py is sourced
    # by bash (cmd.sh) on Linux, where a stray '\r' would corrupt exported values.
    Path(f'{task_dir}/task_param.py').write_text(''.join(lines), newline='\n')
        


def create_task_runs(
    task_root_dir:str,
    custom_settings:pd.DataFrame,
    mode:Literal['single','cluster']='cluster',
    n_workers:int=4,
    max_concurrent_tasks:int=300,
    overwrite:bool=False,
) -> None:
    '''
    Submit the tasks to the cluster using the custom settings.\n
    Parameters
     custom_settings (pd.DataFrame):The custom settings DataFrame.
     python_path (str, only works if mode == "single"): The path to the python executable.
     mode (str): The mode to submit the tasks. Options are "single" or "cluster".
     n_workers (int): The number of workers to use for parallel processing. 
    '''
    
    if mode not in ['single', 'cluster']:
        raise ValueError('Mode must be either "single" or "cluster"!')

    _bash_scripts = Path(LUTO_ROOT) / 'luto/tools/create_task_runs/bash_scripts'
    shutil.copyfile(Path(_bash_scripts) / 'run_all.py', Path(task_root_dir) / 'run_all.py')

    # Read the custom settings file
    custom_settings = custom_settings.dropna(how='all', axis=1)
    custom_settings = custom_settings.set_index('Name')
    # Replace TRUE/FALSE (Excel) with True/False (Python)
    custom_settings = custom_settings.replace({'TRUE': 'True', 'FALSE': 'False'})
    # Check if there are any custom settings
    if custom_settings.columns.size == 0:
        raise ValueError('No custom settings found in the settings_template.csv file!')
    # Evaluate settings that are not originally strings
    with open(f'{task_root_dir}/non_str_val.txt', 'r') as file:
        eval_vars = file.read().splitlines()
        custom_settings.loc[eval_vars] = custom_settings.loc[eval_vars].map(str).map(eval)
        
    def task_wraper(col):
        settings_dict = custom_settings.loc[:, col].copy()
        create_run_folders(task_root_dir, col, n_workers)
        write_settings(f'{task_root_dir}/{col}', settings_dict)
        write_terminal_vars(f'{task_root_dir}/{col}', col, settings_dict)
        if not overwrite:
            submit_task(task_root_dir, col, mode, max_concurrent_tasks)
    
    # Run the tasks in parallel
    tasks = [delayed(task_wraper)(col) for col in custom_settings.columns]
    for result in tqdm(Parallel(n_jobs=n_workers, return_as='generator_unordered')(tasks), total=len(tasks)):
        pass



def get_json_data_from_zip(zip_path, json_filename):
    with zipfile.ZipFile(Path(zip_path), 'r') as zip_ref:
        if f'DATA_REPORT/data/{json_filename}' not in zip_ref.namelist():
            return {}
        with zip_ref.open(f'DATA_REPORT/data/{json_filename}') as f:
            json_part = f.read().decode('utf-8').split('=')[1][:-2] # split at '=' and remove the trailing ';\n'
            json_data = json.loads(json_part)
    return json_data



def return_df_ag(json_data):
    '''
    Ag data is 3-level nested, with region, water supply, and records.
    '''
    if len(json_data) == 0:
        return pd.DataFrame()
    
    records_with_metadata = []
    for region, region_data in json_data.items():
        for water_supply, records in region_data.items():
            for record in records:
                # Expand data points with metadata in one go
                for year, value in record['data']:
                    records_with_metadata.append({
                        'region': region,
                        'water_supply': water_supply, 
                        'name': record['name'],
                        'year': int(year),
                        'value': value
                    })
    return pd.DataFrame(records_with_metadata).query('water_supply != "ALL"')


def return_df_ag_mgt(json_data):
    '''
    Ag management data is 4-level nested, with region, ag-management, water supply, and records.
    '''
    if len(json_data) == 0:
        return pd.DataFrame()
    
    records_with_metadata = []
    for region, region_data in json_data.items():
        for ag_mgt, ag_mgt_data in region_data.items():
            for water_supply, records in ag_mgt_data.items():
                for record in records:
                    # Expand data points with metadata in one go
                    for year, value in record['data']:
                        records_with_metadata.append({
                            'region': region,
                            'ag_mgt': ag_mgt,
                            'water_supply': water_supply, 
                            'name': record['name'],
                            'year': int(year),
                            'value': value
                        })
    return pd.DataFrame(records_with_metadata).query('ag_mgt != "ALL" and water_supply != "ALL"')

def return_df_plain(json_data):
    '''
    Plain data is 2-level nested, with region and records.
    '''
    if len(json_data) == 0:
        return pd.DataFrame()
    
    records_with_metadata = []
    for region, records in json_data.items():
        for record in records:
            # Expand data points with metadata in one go
            for year, value in record['data']:
                records_with_metadata.append({
                    'region': region,
                    'name': record['name'],
                    'year': int(year),
                    'value': value
                })
    return pd.DataFrame(records_with_metadata)



def process_area_category(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'Area_overview_1_Land-use.js')
    return return_df_plain(json_data)

def process_area_non_ag_lu(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'Area_NonAg.js')
    return return_df_plain(json_data)

def process_area_ag_man(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'Area_Am.js')
    return return_df_ag_mgt(json_data)

def process_economic_data(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'Economics_overview_sum.js')
    return return_df_plain(json_data)

def process_production_deviation_data(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'Production_overview_AUS_achive_percent.js')
    return return_df_plain(json_data)

def process_GHG_data(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'GHG_overview_sum.js')
    return return_df_plain(json_data)

def process_bio_data(json_dir_path):
    json_data = get_json_data_from_zip(json_dir_path, 'BIO_GBF2_overview_sum.js')
    return return_df_plain(json_data)



def get_report_df(json_dir_path, run_paras):
    
    df_area_all_lu = process_area_category(json_dir_path)
    df_area_non_ag_lu = process_area_non_ag_lu(json_dir_path)
    df_area_ag_man = process_area_ag_man(json_dir_path)
    df_economy = process_economic_data(json_dir_path)
    df_ghg = process_GHG_data(json_dir_path)
    df_demand_deviation = process_production_deviation_data(json_dir_path)
    df_bio_pct = process_bio_data(json_dir_path)

    report_df = pd.concat([
        df_area_all_lu.assign(Type='Area_broad_category_ha'),
        df_area_non_ag_lu.assign(Type='Area_non_ag_lu_ha'),
        df_area_ag_man.assign(Type='Area_ag_man_ha'),
        df_economy.assign(Type='Economic_AUD'),
        df_demand_deviation.assign(Type='Production_deviation_percent'),
        df_ghg.assign(Type='GHG_tCO2e'),
        df_bio_pct.assign(Type='Bio_relative_to_PRE1750_percent'),
    ]).assign(**run_paras).reset_index(drop=True)

    return report_df



def process_task_root_dirs(task_root_dir, n_workers=10):
    
    grid_search_params = pd.read_csv(f"{task_root_dir}/grid_search_parameters_unique.csv")
    run_dirs = [path.name for path in Path(task_root_dir).iterdir() if path.is_dir()]
    run_dirs = sorted([i for i in run_dirs if 'Run_' in i])
    
    tasks = []
    for run_dir in run_dirs:
        run_idx = re.compile(r'Run_(\d{1,4})').search(run_dir).group(1)
        run_paras = grid_search_params.query(f'run_idx == {int(run_idx)}').to_dict(orient='records')[0]

        # Depending on output structure, the report can be found in different places
        json_dir_path = Path(task_root_dir) / 'Report_Data' / f'Run_{run_idx}.zip'
        if not Path(json_dir_path).exists():
            print(f'Warning: No output found for {run_dir}, skipping...')
            continue
        tasks.append(delayed(get_report_df)(json_dir_path, run_paras))
        
        
    # Concatenate the results, only keep the columns with more than 1 unique value
    out_df = pd.concat(
        tqdm(Parallel(n_jobs=n_workers, return_as='generator_unordered')(tasks), total=len(tasks)), 
        ignore_index=True
    )
    
    return out_df

        

# Export to matplotlib to add hatches
def get_hatch_patches(in_fig: plt.figure, in_df: pd.DataFrame, warp_col: str, shift_col: str):

    # Group the data for rectangle plotting 
    rectangle_map = pd.DataFrame()
    for (_warp_col, _shift_col, _year), _df in in_df.groupby([warp_col, shift_col, 'year'], observed=True):
        rectangle = pd.DataFrame({
            'warp_col': [_warp_col],
            'shift_col': [_shift_col],
            'year': [_year],
            'rect_x_start': [_year + _df['jitter_val'].iloc[0] - (PLOT_COL_WIDTH * 0.8) / 2],
            'rect_x_end': [_year + _df['jitter_val'].iloc[0] + (PLOT_COL_WIDTH * 0.8) / 2],
            'rect_y_start': [_df['value'][_df['value'] < 0].sum()],
            'rect_y_end': [_df['value'][_df['value'] >= 0].sum()],
            'hatch': [_df['hatch_val'].iloc[0]],
        })
        rectangle_map = pd.concat([rectangle, rectangle_map], ignore_index=True)
        
        
    # Add hatch patterns 
    for ax, (_, df) in zip(in_fig.axes, rectangle_map.groupby('warp_col')):
        for _, row in df.iterrows():
            rect = patches.Rectangle(
                (row['rect_x_start'], row['rect_y_start']),
                row['rect_x_end'] - row['rect_x_start'],
                row['rect_y_end'] - row['rect_y_start'],
                hatch=row['hatch'],
                fill=False,
                edgecolor='gray',
                linewidth=0.01,
                alpha=0.5,
                zorder=10
            )
            ax.add_patch(rect)


    # Add legend for the hatches
    legend_patches = [
        patches.Patch(facecolor='none', edgecolor='grey', hatch=i, label=lbl)
        for (i, lbl) in zip(HATCH_PATTERNS, in_df[shift_col].sort_values().unique())
    ]

    # Place hatch legend at relative position
    in_fig.legend(
        handles=legend_patches, 
        title=shift_col, 
        loc='center', 
        bbox_to_anchor=(0.9, 0.78), 
        fontsize=8, 
        frameon=True, 
        facecolor='white', 
        edgecolor='white'
    )
    
    return in_fig
