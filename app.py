import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import pandas as pd
import numpy as np

# Load and prepare data
print("Loading medical appointment data...")
df = pd.read_csv(r"D:\visual\Python\DEPI machine\Material\Python\data\KaggleV2-May-2016.csv")

# Data preprocessing
df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])
df.rename(columns={"ScheduledDay": "ScheduledDate", "AppointmentDay": "AppointmentDate"}, inplace=True)

# Calculate day difference
df["DayDiff"] = (df.AppointmentDate - df.ScheduledDate).dt.days
df["DayDiff"] = df["DayDiff"].apply(lambda x: x if x >= 0 else 0)

# Filter valid ages
df = df[df["Age"] >= 0]

# Convert target variable
df.rename(columns={"No-show": "NoShow"}, inplace=True)
df["NoShow"] = df["NoShow"].apply(lambda x: 1 if x == "Yes" else 0)

# Drop unnecessary columns
df.drop(columns=["AppointmentID"], axis=1, inplace=True)

# Convert gender to numeric
df["Gender"] = df.Gender.apply(lambda x: 1 if x == 'M' else 0)

# Add day of week
df["AppointmentDayOfWeek"] = df.AppointmentDate.dt.day_name()

# Add age groups
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 18, 35, 50, 65, 100], 
                        labels=['0-18', '19-35', '36-50', '51-65', '65+'])

# Add day difference groups
bins = [0, 3, 7, 14, np.inf]
labels = ['0-3 days', '4-7 days', '8-14 days', 'Over 14 days']
df['DayDiffGroup'] = pd.cut(df['DayDiff'], bins=bins, labels=labels, right=True)

# Create combined disease features
df["NumberOfDiseases"] = df[["Hipertension", "Diabetes", "Alcoholism"]].sum(axis=1)
df["DiabetesWithHipertension"] = df[["Hipertension", "Diabetes"]].sum(axis=1)
df["DiabetesWithalcoholism"] = df[["Diabetes", "Alcoholism"]].sum(axis=1)
df["HipertensionWithalcoholism"] = df[["Hipertension", "Alcoholism"]].sum(axis=1)
# Initialize Dash app
app = dash.Dash(__name__, title="Medical Appointment Dashboard")
app.config.suppress_callback_exceptions = True

# Define colors
colors = {
    'background': '#f8f9fa',
    'text': '#2c3e50',
    'primary': '#3498db',
    'secondary': '#e74c3c',
    'success': '#27ae60',
    'warning': '#f39c12',
    'info': '#17a2b8',
    'danger': '#dc3545'
}

# Calculate key metrics
total_appointments = len(df)
no_show_count = df['NoShow'].sum()
show_rate = (total_appointments - no_show_count) / total_appointments * 100
unique_patients = df['PatientId'].nunique()

# Layout
app.layout = html.Div([
    # Header
    html.Div([
        html.H1("🏥 Medical Appointment No-Show Analytics Dashboard", 
                style={'textAlign': 'center', 'color': colors['text'], 'marginBottom': '20px'}),
        html.Hr(style={'border': '2px solid #3498db', 'margin': '20px 0'})
    ]),
    
    # Key Metrics Row
    html.Div([
        html.Div([
            html.H3(f"{total_appointments:,}", style={'color': colors['primary'], 'textAlign': 'center'}),
            html.P("Total Appointments", style={'textAlign': 'center', 'color': colors['text']})
        ], className="metric-card"),
        html.Div([
            html.H3(f"{show_rate:.1f}%", style={'color': colors['success'], 'textAlign': 'center'}),
            html.P("Show Rate", style={'textAlign': 'center', 'color': colors['text']})
        ], className="metric-card"),
        html.Div([
            html.H3(f"{no_show_count:,}", style={'color': colors['danger'], 'textAlign': 'center'}),
            html.P("No-Shows", style={'textAlign': 'center', 'color': colors['text']})
        ], className="metric-card"),
        html.Div([
            html.H3(f"{unique_patients:,}", style={'color': colors['info'], 'textAlign': 'center'}),
            html.P("Unique Patients", style={'textAlign': 'center', 'color': colors['text']})
        ], className="metric-card")
    ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': '30px'}),
    
    # Tabs
    dcc.Tabs([
        # Overview Tab
        dcc.Tab(label='📊 Overview', children=[
            html.Div([
                # Appointment trend over time
                html.Div([
                    html.H3("Appointment Trend Over Time", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(
                        id='appointment-trend-chart',
                        figure=px.line(
                            df.groupby(df['AppointmentDate'].dt.date,observed=False)["PatientId"].count(),
                            y='PatientId',
                            title="Daily appointments count",
                            color_discrete_sequence=[colors['primary']]
                        ).update_layout(
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            xaxis_title="Date",
                            yaxis_title="Appointment Count",
                            showlegend=False
                        )
                    )
                ]),

                html.Div([
                    html.H3("Show Rate Over Time", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(
                        id='show-rate-chart',
                        figure=px.line(
                            df[df["NoShow"] == 0].groupby(df['AppointmentDate'].dt.date,observed=False)["PatientId"].count(),
                            y='PatientId',
                            title="Daily show count",
                            color_discrete_sequence=[colors['success']]
                        ).update_layout(
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            xaxis_title="Date",
                            yaxis_title="Appointment Count",
                            showlegend=False
                        )
                    )
                ]),
                # No-show trend over time
                html.Div([
                    html.H3("No-Show Trend Over Time", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(
                        id='noshow-trend-chart',
                        figure=px.line(
                            df.groupby(df['AppointmentDate'].dt.date,observed=False)['NoShow'].agg(['count', 'sum']).reset_index(),
                            x='AppointmentDate', y='sum',
                            title="Daily No-Show Count",
                            color_discrete_sequence=[colors['danger']]
                        ).update_layout(
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            xaxis_title="Date",
                            yaxis_title="No-Show Count",
                            showlegend=False
                        )
                    )
                ], style={'width': '100%', 'marginBottom': '30px'}),
                
                # Gender and Age Analysis
                html.Div([
                    html.Div([
                        html.H3("No-Show by Gender", style={'textAlign': 'center', 'color': colors['text']}),
                        dcc.Graph(
                            id='gender-chart',
                            figure=px.bar(
                                df.groupby(['Gender', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                x='Gender', y='Count', color='NoShow',
                                color_discrete_map={0: colors['success'], 1: colors['danger']},
                                barmode='group'
                            ).update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                xaxis_title="Gender (0=Female, 1=Male)",
                                yaxis_title="Count"
                            )
                        )
                    ], style={'width': '48%', 'display': 'inline-block'}),
                    
                    html.Div([
                        html.H3("No-Show by Age Group", style={'textAlign': 'center', 'color': colors['text']}),
                        dcc.Graph(
                            id='age-group-chart',
                            figure=px.bar(
                                df.groupby(['AgeGroup', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                x='AgeGroup', y='Count', color='NoShow',
                                color_discrete_map={0: colors['success'], 1: colors['danger']},
                                barmode='group'
                            ).update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                xaxis_title="Age Group",
                                yaxis_title="Count"
                            )
                        )
                    ], style={'width': '48%', 'display': 'inline-block', 'float': 'right'})
                ])
            ])
        ]),
        
        # Key Factors Tab
        dcc.Tab(label='🔍 Key Factors', children=[
            html.Div([
                # SMS Impact
                html.Div([
                    html.H3("Impact of SMS Notifications", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(
                        id='sms-impact-chart',
                        figure=px.bar(
                            df.groupby(['SMS_received', 'NoShow'],observed=False).size().reset_index(name='Count'),
                            x='SMS_received', y='Count', color='NoShow',
                            color_discrete_map={0: colors['success'], 1: colors['danger']},
                            barmode='group'
                        ).update_layout(
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            xaxis_title="SMS Received (0=No, 1=Yes)",
                            yaxis_title="Count"
                        )
                    )
                ], style={'width': '100%', 'marginBottom': '30px'}),
                
                # Day Difference and Day of Week
                html.Div([
                    html.Div([
                        html.H3("No-Show by Scheduling Gap", style={'textAlign': 'center', 'color': colors['text']}),
                        dcc.Graph(
                            id='day-diff-chart',
                            figure=px.bar(
                                df.groupby(['DayDiffGroup', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                x='DayDiffGroup', y='Count', color='NoShow',
                                color_discrete_map={0: colors['success'], 1: colors['danger']},
                                barmode='group'
                            ).update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                xaxis_title="Days Between Schedule and Appointment",
                                yaxis_title="Count"
                            )
                        )
                    ], style={'width': '48%', 'display': 'inline-block'}),
                    
                    html.Div([
                        html.H3("No-Show by Day of Week", style={'textAlign': 'center', 'color': colors['text']}),
                        dcc.Graph(
                            id='day-of-week-chart',
                            figure=px.bar(
                                df.groupby(['AppointmentDayOfWeek', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                x='AppointmentDayOfWeek', y='Count', color='NoShow',
                                color_discrete_map={0: colors['success'], 1: colors['danger']},
                                barmode='group'
                            ).update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                xaxis_title="Day of Week",
                                yaxis_title="Count",
                                xaxis={'tickangle': 45}
                            )
                        )
                    ], style={'width': '48%', 'display': 'inline-block', 'float': 'right'})
                ])
            ])
        ]),
        
        # Health Conditions Tab
        dcc.Tab(label='🏥 Health Conditions', children=[
            html.Div([
                # Individual conditions
                html.Div([
                    html.H3("No-Show by Individual Health Conditions", style={'textAlign': 'center', 'color': colors['text']}),
                    html.Div([
                        html.Div([
                            dcc.Graph(
                                id='hypertension-chart',
                                figure=px.bar(
                                    df.groupby(['Hipertension', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                    x='Hipertension', y='Count', color='NoShow',
                                    color_discrete_map={0: colors['success'], 1: colors['danger']},
                                    barmode='group',
                                    title="Hypertension"
                                ).update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                            )
                        ], style={'width': '33%', 'display': 'inline-block'}),
                        
                        html.Div([
                            dcc.Graph(
                                id='diabetes-chart',
                                figure=px.bar(
                                    df.groupby(['Diabetes', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                    x='Diabetes', y='Count', color='NoShow',
                                    color_discrete_map={0: colors['success'], 1: colors['danger']},
                                    barmode='group',
                                    title="Diabetes"
                                ).update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                            )
                        ], style={'width': '33%', 'display': 'inline-block'}),
                        
                        html.Div([
                            dcc.Graph(
                                id='alcoholism-chart',
                                figure=px.bar(
                                    df.groupby(['Alcoholism', 'NoShow'],observed=False).size().reset_index(name='Count'),
                                    x='Alcoholism', y='Count', color='NoShow',
                                    color_discrete_map={0: colors['success'], 1: colors['danger']},
                                    barmode='group',
                                    title="Alcoholism"
                                ).update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                            )
                        ], style={'width': '33%', 'display': 'inline-block'})
                    ])
                ], style={'marginBottom': '30px'}),
                html.Div([
                    html.H3("No-Show by two conbined Health Conditions", style={'textAlign': 'center', 'color': colors['text']}),
                    html.Div([
                        html.Div([
                            dcc.Graph(
                                id='diabetes-hypertension-chart',
                                figure=px.bar(
                                    df.groupby(["DiabetesWithHipertension", "NoShow"],observed=False).size().reset_index(name="Count"),
                                    x="DiabetesWithHipertension",
                                    y="Count",
                                    color="NoShow",
                                    labels={"Count": "Number of patients", "DiabetesWithHipertension": "Diabetes + Hipertension"},
                                    title="Number of Show and No Show by Diabetes + Hipertension",
                                    color_discrete_map={0: colors['success'], 1: colors['warning'], 2: colors['danger']},
                                    barmode="group"
                                ).update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                            )
                        ], style={'width': '33%', 'display': 'inline-block'}),
                        
                        html.Div([
                            dcc.Graph(
                                id='diabetes-alcoholism-chart',
                                figure=px.bar(df.groupby(["DiabetesWithalcoholism", "NoShow"],observed=False).size().reset_index(name="Count"),
                                        x="DiabetesWithalcoholism",
                                        y="Count",
                                        color="NoShow",
                                        labels={"Count": "Number of patients", "DiabetesWithalcoholism": "Diabetes + Alcoholism"},
                                        title="Number of Show and No Show by Diabetes + Alcoholism",
                                        color_discrete_map={0: colors['success'], 1: colors['warning'], 2: colors['danger']},
                                        barmode="group"
                                ).update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                            )
                        ], style={'width': '33%', 'display': 'inline-block'}),
                        
                        html.Div([
                            dcc.Graph(
                                id='hypertension-alcoholism-chart',
                                figure=px.bar(df.groupby(["HipertensionWithalcoholism", "NoShow"],observed=False).size().reset_index(name="Count"),
                                        x="HipertensionWithalcoholism",
                                        y="Count",
                                        color="NoShow",
                                        labels={"Count": "Number of patients", "HipertensionWithalcoholism": "Hipertension + Alcoholism"},
                                        title="Number of Show and No Show by Hipertension + Alcoholism",
                                        color_discrete_map={0: colors['success'], 1: colors['warning'], 2: colors['danger']},
                                        barmode="group"
                                ).update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                            )
                        ], style={'width': '33%', 'display': 'inline-block'})
                    ])
                ], style={'marginBottom': '30px'}),
                # Combined conditions
                html.Div([
                    html.H3("No-Show by Number of Health Conditions", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(
                        id='combined-conditions-chart',
                        figure=px.bar(
                            df.groupby(['NumberOfDiseases', 'NoShow'],observed=False).size().reset_index(name='Count'),
                            x='NumberOfDiseases', y='Count', color='NoShow',
                            color_discrete_map={0: colors['success'], 1: colors['danger']},
                            barmode='group'
                        ).update_layout(
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            xaxis_title="Number of Health Conditions",
                            yaxis_title="Count"
                        )
                    )
                ])
            ])
        ]),
        
        # Geographic Analysis Tab
        dcc.Tab(label='🌍 Geographic Analysis', children=[
            html.Div([
                # Top neighborhoods by appointments and no-shows
                html.Div([
                    html.H3("Top 10 Neighborhoods by Total Appointments", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(
                        id='top-neighborhoods-chart',
                        figure=px.bar(
                            df.groupby('Neighbourhood',observed=False).size().sort_values(ascending=False).head(10).reset_index(name='Count'),
                            x='Neighbourhood', y='Count',
                            color='Count',
                            color_continuous_scale='Blues'
                        ).update_layout(
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            xaxis_title="Neighborhood",
                            yaxis_title="Total Appointments",
                            xaxis={'tickangle': 45},
                            showlegend=False
                        )
                    )
                ], style={'width': '100%', 'marginBottom': '30px'}),
                
                # No-show rates by neighborhood
                html.Div([
                    html.H3("No-Show Rates by Top 10 Neighborhoods", style={'textAlign': 'center', 'color': colors['text']}),
                    dcc.Graph(id='neighborhood-noshow-rates')
                    # Showed by callback
                ])
            ])
        ]),
        
        # Insights & Recommendations Tab
        dcc.Tab(label='💡 Insights & Recommendations', children=[
            html.Div([
                # Key Insights
                html.Div([
                    html.H3("Key Insights", style={'textAlign': 'center', 'color': colors['text'], 'marginBottom': '20px'}),
                    
                    html.Div([
                        html.Div([
                            html.H4("🔴 High Risk Factors", style={'color': colors['danger']}),
                            html.Ul([
                                html.Li("Patients who don't receive SMS reminders have higher no-show rates"),
                                html.Li("Longer scheduling gaps (>14 days) correlate with more no-shows"),
                                html.Li("Weekend appointments tend to have slightly higher no-show rates"),
                                html.Li("Younger patients (0-18) may have different attendance patterns")
                            ])
                        ], className="insights-card", style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                        
                        html.Div([
                            html.H4("🟢 Protective Factors", style={'color': colors['success']}),
                            html.Ul([
                                html.Li("Patients with chronic conditions (diabetes, hypertension) show better attendance"),
                                html.Li("SMS reminders significantly improve show-up rates"),
                                html.Li("Mid-week appointments have better attendance"),
                                html.Li("Shorter scheduling gaps improve attendance")
                            ])
                        ], className="insights-card", style={'width': '48%', 'display': 'inline-block', 'float': 'right', 'verticalAlign': 'top'})
                    ])
                ], style={'marginBottom': '40px'}),
                
                # Recommendations
                html.Div([
                    html.H3("📋 Recommendations", style={'textAlign': 'center', 'color': colors['text'], 'marginBottom': '20px'}),
                    
                    html.Div([
                        html.Div([
                            html.H4("🚀 Immediate Actions", style={'color': colors['primary']}),
                            html.Ol([
                                html.Li("Implement SMS reminder system for all appointments"),
                                html.Li("Send multiple reminders: 7 days, 3 days, and 1 day before"),
                                html.Li("Prioritize shorter scheduling gaps when possible"),
                                html.Li("Consider double-booking for high-risk appointment slots")
                            ])
                        ], className="recommendations-card"),
                        
                        html.Div([
                            html.H4("📊 Monitoring & Analysis", style={'color': colors['info']}),
                            html.Ol([
                                html.Li("Track no-show rates by neighborhood and adjust resources accordingly"),
                                html.Li("Monitor the effectiveness of SMS reminders continuously"),
                                html.Li("Analyze seasonal patterns in appointment attendance"),
                                html.Li("Implement patient risk scoring based on historical patterns")
                            ])
                        ], className="recommendations-card")
                    ])
                ])
            ])
        ])
    ], style={'marginTop': '20px'})
], style={'backgroundColor': colors['background'], 'padding': '20px'})

# Callback for neighborhood no-show rates
@app.callback(
    Output('neighborhood-noshow-rates', 'figure'),
    Input('neighborhood-noshow-rates', 'id')
)
def update_neighborhood_noshow_rates(id):
    # Calculate no-show rates by neighborhood
    neighborhood_stats = df.groupby('Neighbourhood').agg({
        'NoShow': ['count', 'sum']
    }).reset_index()
    neighborhood_stats.columns = ['Neighbourhood', 'Total', 'NoShows']
    neighborhood_stats['NoShowRate'] = (neighborhood_stats['NoShows'] / neighborhood_stats['Total']) * 100
    
    # Get top 10 neighborhoods by total appointments
    top_neighborhoods = neighborhood_stats.nlargest(10, 'Total')
    
    fig = px.bar(
        top_neighborhoods,
        x='Neighbourhood',
        y='NoShowRate',
        color='NoShowRate',
        color_continuous_scale='Reds',
        title="No-Show Rates by Top 10 Neighborhoods"
    )
    
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis_title="Neighborhood",
        yaxis_title="No-Show Rate (%)",
        xaxis={'tickangle': 45},
        showlegend=False
    )
    
    return fig

# CSS styles
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        <title>Medical Appointment Dashboard</title>
        <style>
            .metric-card h3 {
                margin: 0;
                font-size: 2em;
                font-weight: bold;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

if __name__ == '__main__':
    app.run(debug=True, port=8051)