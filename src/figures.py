"""Tracés à partir des CSV. Matplotlib ne participe à aucun calcul du modèle."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import MNIST, ROOT

BLUE, RED, GREEN = '#174a7c', '#cc572b', '#008276'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': '#293f52', 'axes.titleweight':'bold',
                     'font.size':10, 'axes.titlesize':12, 'axes.titlepad':12,
                     'axes.edgecolor':'#98abb9', 'axes.axisbelow':True,
                     'legend.frameon':False, 'lines.linewidth':2})


def rows(name):
    with (ROOT/'experiments'/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def col(records, key):
    return [float(r[key]) for r in records]


def axes(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', color='#dfe6ed')


def save(fig, name):
    fig.savefig(ROOT/'figures'/f'{name}.png', dpi=155, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def binary():
    for method in ('perceptron', 'wh'):
        fig, (a,b) = plt.subplots(1,2, figsize=(11,3.8), layout='constrained')
        history = rows(method)
        if method == 'perceptron':
            axes(a,'Apprentissage du perceptron','Époque','Erreurs sur 2 motifs')
            a.step(col(history,'epoch'),col(history,'errors'),where='post',color=BLUE,marker='o')
            a.set(xticks=range(5),yticks=[0,1,2],ylim=(-.1,2.1))
        else:
            axes(a,'Apprentissage de Widrow–Hoff','Époque','Perte L (échelle logarithmique)')
            a.semilogy(col(history,'epoch'),col(history,'loss'),color=BLUE)
            a.axhline(.0001, color=RED, linestyle=':',label='Seuil de 0,0001')
            a.legend()
        axes(b,'50 copies par chiffre et par niveau','Pixels inversés demandés (%)','Erreurs (%)')
        for label, style in [('perceptron','-'),('wh','--')]:
            if method == 'perceptron' and label=='wh':
                continue
            for digit,color in [('0',BLUE),('1',RED)]:
                data = [r for r in rows('noise') if r['method']==label and r['digit']==digit]
                name = 'Perceptron' if label=='perceptron' else 'Widrow–Hoff'
                b.plot(col(data,'percent'),col(data,'error_pct'),style,color=color,
                       marker='o' if label=='perceptron' else 's',markersize=4,label=f'{name} · {digit}')
        b.legend(fontsize=9,loc='center right',facecolor='white',frameon=True,framealpha=.95)
        b.set(ylim=(-5,105))
        save(fig, method)


def multiclass():
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    data = rows('ten')
    axes(a,'Reconnaissance des dix motifs','Époque (échelle dilatée au départ)','Réponses correctes (%)')
    a.plot(col(data,'epoch'),col(data,'accuracy'),color=BLUE)
    a.set_xscale('symlog',linthresh=10)
    ticks = [0,5,10,30,100,300,1000]
    a.set_xticks(ticks,labels=ticks)
    a.set_ylim(0,105)
    matrix = [[int(r[str(i)]) for i in range(10)] for r in rows('confusion')]
    b.imshow(matrix,cmap='Blues',vmin=0,vmax=50)
    b.set(title='500 copies à 10 % de bruit',ylabel='Chiffre réel',xlabel='Chiffre prédit',
          xticks=range(10),yticks=range(10))
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            b.text(j,i,str(value),ha='center',va='center',fontsize=8,
                   color='white' if value>25 else BLUE if value else '#9babb9')
    save(fig,'ten')


def mnist():
    fig, panels = plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
    for ax, name in zip(panels.flat,['pilot','seed42','seed43','seed44']):
        data = [r for r in rows('mnist') if r['model']==name]
        axes(ax, f"Graine {data[0]['seed']}   ·   η = {data[0]['eta']}",'Époque','Perte L')
        for key,label,color,marker in [('train_loss','Train',BLUE,'o'),('val_loss','Validation',RED,'s')]:
            ax.plot(col(data,'epoch'),col(data,key),marker=marker,label=label,color=color,markersize=4)
        ax.set_xticks(range(1,6))
        ax.legend()
    save(fig,'mnist')
    fig, panels = plt.subplots(2,5,figsize=(9,4),layout='constrained')
    with (MNIST/'t10k-images-idx3-ubyte').open('rb') as f:
        f.seek(16)
        for ax, row in zip(panels.flat, rows('examples')[:10]):
            image = f.read(784)
            ax.imshow([list(image[i:i+28]) for i in range(0,784,28)],cmap='gray',vmin=0,vmax=255)
            ax.set_title(f"{row['actual']} → {row['prediction']}",pad=5)
            ax.axis('off')
    fig.suptitle('MNIST  ·  chiffre réel → prédiction FP32  ·  graine 42',fontweight='bold')
    save(fig,'examples')


def quantization():
    fig, panels = plt.subplots(2,2,figsize=(11,6.8),layout='constrained',sharey=True)
    records = rows('quantization')
    for i, (key,condition) in enumerate([('acc_clean','Images propres'),('acc_noisy','78 pixels inversés')]):
        for j, (mode,label) in enumerate([('global','échelle globale'),('layer','par couche')]):
            ax = panels[i,j]
            axes(ax,condition+' · '+label,'Précision (bits)','Reconnaissance (%)')
            for seed,color,marker,style in zip(('42','43','44'),(BLUE,RED,GREEN),'os^',('-','--',':')):
                data = [r for r in records if r['seed']==seed and r['scale_mode'] in (mode,'fp32')]
                ax.plot(range(4),col(data,key),color=color,marker=marker,linestyle=style,label=seed)
            ax.set_xticks(range(4), labels=['32','8','4','2'])
            ax.set_ylim(0,100)
            ax.legend(ncol=3,loc='lower left',fontsize=9)
    save(fig,'quantization')


if __name__ == '__main__':
    binary()
    multiclass()
    mnist()
    quantization()
